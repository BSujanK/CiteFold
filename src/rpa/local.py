"""Extractive answers from the indexed papers. No provider calls or generated claims."""

import json
import re
from functools import lru_cache
from pathlib import Path

from .answer import Evidence, check
from .embed import tokens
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
    quotes: dict[str, str] = {}
    with trace.step("tool", "search_index", query=question) as step:
        ranked = []
        if phrases:
            for i, paper in enumerate(named or box.papers.values()):
                chunks = _sources(box, paper, True)
                patterns = [literal(x) for x in ([phrases[i]] if len(named) == len(phrases) else phrases)]
                for pat in patterns:
                    ranked.append(
                        [(c, excerpt(c.text, m.start(), m.end())) for c in chunks if (m := pat.search(c.text))][:8]
                    )
        else:
            for scope, topic in aspects(question, catalog):
                terms = set(tokens(topic)) - STOP
                hits = (
                    box.index.search(topic, max(12, box.settings.top_k), box.settings.retrieval_mode) if terms else []
                )
                if not scope:
                    ranked.append(_rank(hits, terms, False)[:8])
                for key in scope:
                    chunks = _sources(box, box.papers[key], False)
                    semantic = {c.chunk_id: 2 / (1 + i / 3) for i, c in enumerate(hits) if c.paper_id == key}
                    ranked.append(_rank(chunks, terms, True, semantic)[:8])
        for position in range(8):
            for group in ranked:
                if position >= len(group):
                    continue
                chunk, quote = group[position]
                if chunk.chunk_id in quotes:
                    continue
                quotes[chunk.chunk_id] = quote
                evidence.add(chunk, "index")
        trace.record.evidence = list(evidence.passages.values())
        step.output = ToolOutput("No matching passages.", trace.record.evidence).summary()

    with trace.step("verify", "check citations") as step:
        lines: list[str] = []
        citations = []
        seen: set[str] = set()
        per_paper: dict[str, int] = {}
        for passage in trace.record.evidence:
            c = passage.chunk
            if per_paper.get(c.paper_id, 0) >= (4 if len(named) > 1 else 8):
                continue
            quote = quotes[c.chunk_id]
            if quote in seen:
                continue
            seen.add(quote)
            number = len(lines) + 1
            per_paper[c.paper_id] = per_paper.get(c.paper_id, 0) + 1
            meta = box.papers.get(c.paper_id)
            label = meta.short if meta and meta.short else c.title
            display = quote.replace("[", "(").replace("]", ")")
            lines.append(f"**{label}** \u2014 \u201c{display}\u201d [{number}]")
            citations.append(dict(n=number, evidence_id=passage.evidence_id, quote=quote))
            if number >= max(8, len(named)):
                break
        status = "partial" if len(per_paper) < len(named) else "answered"
        text = "Matching passages from the local library\n\n" + "\n\n".join(lines)
        if not lines:
            status, text = "not_found", "No matching passages. Try a paper name and a specific term."
        result, problems = check(json.dumps(dict(status=status, answer=text, citations=citations)), evidence)
        step.output = {
            "verified": sum(c.verified for c in result.citations),
            "citations": len(lines),
            "problems": problems,
        }
        return result


def _rank(
    chunks: list[Chunk], terms: set[str], named: bool, semantic: dict[str, float] | None = None
) -> list[tuple[Chunk, str]]:
    candidates = []
    for rank, chunk in enumerate(chunks):
        best = -1.0
        quote = ""
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", chunk.text):
            words = sentence.split()
            if len(words) < 4 or len(sentence) < 16:
                continue
            for start in range(0, len(words), 48):
                fragment = " ".join(words[start : start + 90])
                matched = terms.intersection(tokens(fragment))
                if (terms and not matched) or len(fragment) < 16 or len(fragment) > 900:
                    continue
                score = len(matched) + 0.4 * fragment.endswith(".") + 0.3 * (start == 0)
                # Prefer a specific model identifier over a generic mention of the task.
                if any("-" in token and set(token.split("-")) & terms for token in tokens(fragment)):
                    score += 2.0
                if "model" in terms and re.search(r"\b[\w-]+-\d{2,}\b", fragment):
                    score += 1.5
                score += 0.5 * bool(re.search(r"\d+%", fragment))
                score -= 0.7 * bool(re.search(r"\bet al\.|https?://", fragment))
                if score > best:
                    best, quote = score, fragment
        if quote:
            priority = (
                best
                + (semantic or {}).get(chunk.chunk_id, 0)
                + (0.5 if named and chunk.page == 1 else 0)
                + 1 / (rank + 1)
            )
            candidates.append((priority, chunk, quote))
    return [(chunk, quote) for _, chunk, quote in sorted(candidates, key=lambda item: -item[0])]
