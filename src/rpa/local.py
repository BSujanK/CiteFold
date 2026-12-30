"""Extractive answers from the indexed papers. No provider calls or generated claims."""

import json
import re
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from .answer import Evidence, check
from .embed import tokens
from .index import research_terms
from .models import Answer, Chunk, PaperMeta
from .passages import STOP, aspects, excerpt, literal, parse_query
from .tools import Toolbox, ToolOutput
from .trace import Trace


@lru_cache(maxsize=32)
def _pdf_text(path: Path, modified: int) -> tuple[str, ...]:
    from .pages import pypdfium2, pypdfium2_lock

    with pypdfium2_lock, pypdfium2.PdfDocument(path) as doc:
        return tuple(
            re.sub(r"\s+", " ", doc[i].get_textpage().get_text_bounded()).replace("\x02", "") for i in range(len(doc))
        )


def _sources(box: Toolbox, paper: PaperMeta, exact: bool) -> list[Chunk]:
    if exact:
        path = box.library.pdf_path(paper.paper_id)
        if path.is_file():
            pages = _pdf_text(path, path.stat().st_mtime_ns)
            return [
                Chunk(
                    chunk_id=f"{paper.paper_id}:pdf:{n}",
                    paper_id=paper.paper_id,
                    title=paper.title,
                    section="",
                    page=n,
                    text=text,
                )
                for n, text in enumerate(pages, 1)
            ]
    if not box.library.parsed(paper):
        return []
    return [c for c in box.library.get(paper).chunks if c.searchable]


def answer(question: str, box: Toolbox, trace: Trace) -> Answer:
    evidence = Evidence()
    catalog = [(p.paper_id, p.short, p.title) for p in box.papers.values()]
    keys, _, phrases = parse_query(question, catalog)
    named = [box.papers[k] for k in keys]
    selected: list[tuple[str, Chunk, str]] = []
    used: set[tuple[str, str]] = set()
    with trace.step("tool", "search_index", query=question) as step:
        ranked: list[list[tuple[Chunk, str]]] = []
        if phrases:
            # An unscoped phrase needs one match anywhere, not a match in every paper.
            groups: dict[tuple[str, str], list[tuple[Chunk, str]]] = {}
            for i, paper in enumerate(named or box.papers.values()):
                chunks = _sources(box, paper, True)
                requested = [phrases[i]] if len(named) == len(phrases) else phrases
                for phrase in requested:
                    group = groups.setdefault((paper.paper_id if named else "", phrase), [])
                    if len(group) >= 8:
                        continue
                    pattern = literal(phrase)
                    for chunk in chunks:
                        match = pattern.search(chunk.text)
                        if match:
                            group.append((chunk, excerpt(chunk.text, match.start(), match.end())))
                            if len(group) >= 8:
                                break
            ranked.extend(groups.values())
        else:
            for scope, topic in aspects(question, catalog):
                terms = set(tokens(topic)) - STOP
                cues = set(tokens(research_terms(topic))) - terms - STOP
                for key in scope or [""]:
                    # Bound repeated searches even for very large comparison requests.
                    if len(ranked) >= 8:
                        ranked.append([])
                        break
                    target = box.papers.get(key)
                    query = f"{target.short or key} {topic}" if target else topic
                    hits = (
                        box.index.search(query, max(12, box.settings.top_k), box.settings.retrieval_mode)
                        if terms
                        else []
                    )
                    if target:
                        hits = [c for c in hits if c.paper_id == key]
                    pool = {c.chunk_id: c for c in hits}
                    if target:
                        for chunk in _sources(box, target, False):
                            pool.setdefault(chunk.chunk_id, chunk)
                    priorities = {c.chunk_id: 2 / (1 + i / 3) for i, c in enumerate(hits)}
                    candidates = _rank(
                        list(pool.values()), terms, bool(key), priorities, cues, topic, comparison=len(named) > 1
                    )
                    ranked.append(candidates)
        missing = any(not group for group in ranked)
        for position in range(8):
            for group in ranked:
                if position >= len(group):
                    continue
                chunk, quote = group[position]
                if (chunk.paper_id, quote) in used:
                    continue
                used.add((chunk.paper_id, quote))
                selected.append((evidence.add(chunk, "index").evidence_id, chunk, quote))
        trace.record.evidence = list(evidence.passages.values())
        step.output = ToolOutput("No matching passages.", trace.record.evidence).summary()

    with trace.step("verify", "check citations") as step:
        lines: list[str] = []
        citations = []
        per_paper: dict[str, int] = {}
        for evidence_id, c, quote in selected:
            if per_paper.get(c.paper_id, 0) >= (4 if len(named) > 1 else 8):
                continue
            number = len(lines) + 1
            per_paper[c.paper_id] = per_paper.get(c.paper_id, 0) + 1
            meta = box.papers.get(c.paper_id)
            label = meta.short if meta and meta.short else c.title
            display = quote.replace("[", "(").replace("]", ")")
            lines.append(f"**{label}** \u2014 \u201c{display}\u201d [{number}]")
            citations.append(dict(n=number, evidence_id=evidence_id, quote=quote))
            if number >= max(8, len(named)):
                break
        absent = [p.short or p.paper_id for p in named if p.paper_id not in per_paper]
        status = "partial" if missing or absent else "answered"
        text = "Matching passages from the local library\n\n" + "\n\n".join(lines)
        if absent:
            text += "\n\nMatching evidence was not found for " + ", ".join(absent) + "."
        elif missing:
            text += "\n\nSome requested passages were not found."
        if not lines:
            status, text = "not_found", "No matching passages. Try a paper name and a specific term."
        result, problems = check(
            json.dumps(dict(status=status, answer=text, citations=citations)), evidence, extractive=True
        )
        step.output = {
            "verified": sum(c.verified for c in result.citations),
            "citations": len(lines),
            "problems": problems,
        }
        return result


# Retrieval features describe common scientific questions. They never alter a quote.
_FEATURES = (
    (
        r"how (?:many|much|long|often)|number|size|length|score|rate|accuracy|percent|"
        r"count|threshold|cost|better|best|increase|decrease|improve|hurt",
        r"\b\d+(?:\.\d+)?(?:%|[kmb]\b|\b)",
    ),
    (
        r"model|version|setting|parameter|implementation|software|temperature|llm",
        r"\b[a-z]+[-.]?\d+[.-]\d+|\b\w+\s*=\s*\d|we (?:use|adopt|leverage|implement)",
    ),
    (r"example|case|illustrat|scenario", r"example|suppose|scenario|consider|illustrat"),
    (r"why|reason|because|explain|necessary", r"because|necessary|therefore|since|due to|as a result|in order to"),
    (
        r"compar|differ|versus|baseline|instead|ablation|other systems",
        r"whereas|while|unlike|compared|baseline|outperform|ablation|\bvs\b",
    ),
    (r"train|tune|dataset|data|sample", r"train|tun(?:e|ing)|dataset|corpus|annotat|collected"),
    (r"task|experiment|evaluation|tested|test |tried", r"evaluat|benchmark|task|experiment|test(?:ed|ing)"),
    (
        r"definition|what is|mean|stands for|components|architecture",
        r"refers to|defined as|consists? of| = |compris|denote",
    ),
    (
        r"how|method|mechanism|architect|approach|design",
        r"we (?:use|adopt|implement|propose|introduce|design)|our (?:method|approach|system)|implementation",
    ),
)


@lru_cache(maxsize=8192)
def _roots(word: str) -> str:
    if len(word) < 6 or not word.isalpha():
        return word
    base = re.sub(r"(?:ation|ing|ness|ed|es|ly|e)$", "", word)
    return base if len(base) >= 4 else word


# A query can name a measurement without using the units or terminology in the paper.
# Group equivalent surface forms, distinct from the broader retrieval cues.
_DIMENSIONS = (
    ("combine", "merge", "merging", "fusion", "aggregation", "aggregate"),
    ("representation", "vector", "embedding", "embeddings", "encode", "encoding"),
    ("label", "attribute", "tag", "annotation"),
    ("compress", "compression", "compact", "condense"),
    ("change", "update", "modify", "edit", "edited", "revision"),
    ("hierarchy", "hierarchical", "tiered"),
    ("time", "temporal", "timestamp", "chronological"),
    ("scaling", "scale", "scalability"),
    ("conversation", "conversational", "dialog", "dialogue", "chat"),
    ("latency", "runtime", "milliseconds", "seconds", "ms", "duration"),
    ("accuracy", "accurate", "correctness", "correct"),
    ("cost", "costs", "price", "pricing", "expenses"),
    ("dataset", "datasets", "corpus", "corpora"),
    ("storage", "store", "stored", "storing", "persist", "persistence"),
    ("search", "retrieve", "retrieval", "retrieved", "retrieving", "lookup"),
    ("forget", "forgetting", "discard", "eviction", "delete", "deletion"),
    ("benchmark", "evaluation", "evaluate", "evaluated", "assessed", "tested"),
    ("metric", "measure", "measured", "metrics"),
    ("model", "llm", "backbone"),
    ("summarize", "summarization", "summary", "summaries", "summarized"),
    ("update", "updated", "updating", "revision", "revise"),
    ("training", "train", "trained", "tune", "tuning", "fine-tuning"),
    ("error", "errors", "failure", "fail", "fails", "failed"),
    ("annotators", "annotation", "annotate", "annotated", "labeling"),
    ("limitation", "limitations", "weakness", "drawback", "shortcoming"),
)
_FAMILIES = tuple(frozenset(tokens(" ".join(group))) for group in _DIMENSIONS)


def _equivalents(terms: set[str]) -> set[str]:
    return {word for family in _FAMILIES if family & terms for word in family} - terms


def _rank(
    chunks: list[Chunk],
    terms: set[str],
    named: bool,
    semantic: dict[str, float],
    cues: set[str],
    topic: str,
    *,
    comparison: bool = False,
) -> list[tuple[Chunk, str]]:
    features = [re.compile(hit, re.I) for trigger, hit in _FEATURES if re.search(trigger, topic, re.I)]
    parts = tokens(topic)
    adjacent = list(pairwise(parts))
    equivalents = _equivalents(terms)
    roots = {_roots(t) for t in terms}
    candidates = []
    for rank, chunk in enumerate(chunks):
        prior = semantic.get(chunk.chunk_id, 0)
        context = set(tokens(chunk.text))
        overlap = len(terms & context)
        if terms and not overlap and not (prior and cues & context) and not (equivalents & context):
            continue
        for sentence in re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<!et al\.)(?<=[.!?])\s+|\n+", chunk.text):
            words = sentence.split()
            if len(words) < 4:
                continue
            for start in range(0, len(words), 56):
                fragment = " ".join(words[start : start + 72])
                if not 16 <= len(fragment) <= 900:
                    continue
                parts = tokens(fragment)
                found = set(parts)
                matched = terms & found
                related = cues & found
                variants = (roots & {_roots(w) for w in found}) - {_roots(w) for w in matched}
                alternatives = (found & equivalents) - related
                # Synonyms are weak signals. Require independent support for paraphrases.
                anchored = bool(overlap or len(terms) == 1 or len(alternatives | related) >= 2)
                fit = sum(bool(f.search(fragment)) for f in features)
                contribution = bool(
                    comparison
                    and named
                    and prior
                    and overlap
                    and re.search(
                        r"\b(?:we|our (?:method|system|model)|this (?:work|paper))\b.{0,36}"
                        r"\b(?:propos\w*|introduc\w*|design\w*|present\w*|achiev\w*|demonstrat\w*|outperform\w*)",
                        fragment,
                        re.I,
                    )
                )
                if (
                    terms
                    and not contribution
                    and not matched
                    and not variants
                    and not (alternatives and anchored)
                    and not (prior and ((related and (anchored or (named and fit))) or (fit and overlap >= 2)))
                ):
                    continue
                score = len(matched) + 0.9 * len(variants) + len(related) + 1.25 * min(2, fit)
                score += 0.6 * min(len(alternatives), 2) + 1.5 * contribution
                pairs = set(pairwise(parts))
                score += 0.6 * sum(p in pairs for p in adjacent)
                score += 0.2 * overlap + 0.8 * prior + 0.25 / (rank + 1)
                if fit and not matched and not related and not variants:
                    score -= 0.6
                score += 0.4 * fragment.endswith(".") + 0.25 * (start == 0)
                score += 0.5 * (named and chunk.page == 1)
                score -= 1.2 * bool(re.search(r"\bet al\.|https?://|arXiv preprint", fragment))
                candidates.append((score, chunk, fragment, matched))
    # For comparisons, avoid spending all slots on restatements of a single result.
    uncovered = set(terms) if comparison else set()

    def priority(row: tuple[float, Chunk, str, set[str]]) -> float:
        score, chunk, _, covered = row
        if uncovered:
            score += 0.9 * len(uncovered & covered)
        return score - counts.get(chunk.chunk_id, 0)

    result: list[tuple[Chunk, str]] = []
    counts: dict[str, int] = {}
    while candidates and len(result) < 8:
        best = max(candidates, key=priority)
        candidates.remove(best)
        _, chunk, fragment, covered = best
        if counts.get(chunk.chunk_id, 0) >= 3 or any(fragment in text for _, text in result):
            continue
        counts[chunk.chunk_id] = counts.get(chunk.chunk_id, 0) + 1
        uncovered.difference_update(covered)
        result.append((chunk, fragment))
    return result
