"""Rank overlapping source windows with lexical and optional offline BGE signals."""

import gzip
import hashlib
import html
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from dense import Dense
from passages import BREAK, STOP, aspects, excerpt, literal, parse_query


@lru_cache(maxsize=2)
def load_pair_model(root):
    if not (root / "rerank.onnx").exists():
        return None
    import onnxruntime as ort
    from tokenizers import Tokenizer

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    model = ort.InferenceSession(str(root / "rerank.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(root / "rerank.json"))
    tokenizer.enable_truncation(384)
    return model, tokenizer


def combine_ranks(root, question, rows, titles):
    if len(rows) < 2 or not (pair := load_pair_model(root)):
        return rows
    import numpy as np

    model, tokenizer = pair

    def relevance(index):
        _, meta, n, text = rows[index]
        heading = titles.get((meta["paper_id"], n), "")
        ids = tokenizer.encode(question, heading + " " + text)
        inputs = np.array([ids.ids], dtype=np.int64)
        return float(
            model.run(
                None,
                {
                    "input_ids": inputs,
                    "attention_mask": np.ones_like(inputs),
                    "token_type_ids": np.array([ids.type_ids], dtype=np.int64),
                },
            )[0][0][0]
        )

    # Reciprocal rank fusion preserves both direct and contextual matches.
    order = sorted(range(min(24, len(rows))), key=relevance, reverse=True)
    positions = {index: rank for rank, index in enumerate(order)}
    order.sort(key=lambda i: -1 / (8 + i) - 1.5 / (8 + positions[i]))
    return [rows[i] for i in order] + rows[len(order) :]


def stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def words(text):
    return {stem(w) for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in STOP}


# Generic framing should not outrank identifiers or technical nouns.
FRAMING = words(
    "evidence findings discuss according connect explain relate contrast regarding consider include describe"
)


def intent_signals(query):
    """Score evidence types that answer a question, beyond topical similarity."""
    rules = [
        (
            r"dimensions|evaluation criteria",
            [
                (
                    r"\b(?:offer|propose|define|introduce|provide|adopt)\b.{0,50}\b(?:metrics|abilities|dimensions|criteria|categories)\b",
                    22,
                )
            ],
        ),
        (
            r"dimension|criteria|capabilities",
            [
                (
                    r"\b(?:two|three|four|five|six|seven|\d+)\s+(?:\w+\s+){0,2}(?:metrics|abilities|dimensions|criteria|categories)\b",
                    12,
                )
            ],
        ),
        (r"how often|frequency of", [(r"\d+(?:\.\d+)?%", 12)]),
        (r"before .*start|at the outset", [(r"\b(?:initial|initialized|initialization)\b", 14)]),
        (r"issue commands|avatar", [(r"\b(?:api|apis|controls|interface)\b", 12)]),
        (r"represented together|aggregate|pooling", [(r"\b(?:averag\w*|aggregat\w*|pool\w*|concatenat\w*)\b", 12)]),
        (r"reporting|articulat|verbaliz", [(r"explicit\w*|verbal\w*", 10)]),
        (r"grade answers|grading|answer quality", [(r"\bjudge\b.{0,100}\b(?:score|metric|evaluat\w*)", 14)]),
        (
            r"chain|several lookups|follow .*references",
            [(r"\b(?:nested|multi[- ]?hop|recursive|multiple data sources)\b", 18)],
        ),
        (
            r"entire|whole|all earlier",
            [
                (
                    r"(?:history|conversation|long.context).{0,260}(?:inefficient|susceptible|degradation|struggle|distract)",
                    36,
                )
            ],
        ),
        (
            r"\b(?:paragraph|passage|fragment)\b",
            [(r"\b(?:find|locate|retriev\w*|identify)\b.{0,45}\b(?:paragraph|passage|fragment)s?\b", 18)],
        ),
        (
            r"entire|all earlier|whole|full history",
            [
                (r"\b(?:full|entire|complete|whole)[- ](?:context|history|conversation|dialogue)", 12),
                (r"inefficient|susceptible|forgetting|degradation|lost.in.the.middle|distract", 8),
            ],
        ),
        (
            r"how .*link|graph entry|mapping",
            [(r"\b(?:match|link|map|connect)\w*\b.{0,60}\b(?:query|entities|nodes|triples)\b", 10)],
        ),
        (
            r"how many|how much|setting|hyperparameter|random|configuration",
            [
                (r"\b(?:set|choose|chosen|fixed|employ|use|parameter|default)\b.{0,60}\d", 7),
                (r"\b\w{1,3}\s*=\s*\d+|\btop[- ]?\d+|\btemperature\b", 7),
            ],
        ),
        (
            r"\b(?:llm|model|sampling|configuration)\b",
            [
                (
                    r"\b(?:gpt|llama|mistral|bert|claude|gemini)[- .]?\d[\w.-]*.{0,150}"
                    r"\b(?:temperature|sampling|token)",
                    11,
                )
            ],
        ),
        (
            r"\b(?:tried|beyond|generalization|transfer)\b",
            [(r"\b(?:extend\w*|generaliz\w*|adapt\w*)\b.{0,100}\b(?:task|domain|setting)", 22)],
        ),
        (
            r"\b(?:components?|contain|format|form|structure|representation)\b",
            [(r"\b(?:first|one)\b.{0,180}\b(?:second|another)\b", 12)],
        ),
        (
            r"metrics?|measure|evaluate|competenc|abilit",
            [
                (r"\b(?:evaluation|assessment|performance)\s+(?:metrics?|criteria|protocol)", 9),
                (r"\b(?:accuracy|recall|precision|F1|ROUGE|BLEU|AUC|judge)\b", 4),
            ],
        ),
        (
            r"\b(?:case|example|illustrate|illustration)\b",
            [(r"\b(?:case study|for example|for instance|illustrat\w+|qualitative)\b", 10)],
        ),
        (
            r"how well|effect|useful|contribut|impact|affect|benefit|hurt",
            [(r"\b(?:ablation|sensitivity|without|improvement|decreas\w+|increas\w+)\b", 8)],
        ),
        (
            r"format|what form|structure|consist|represent|contain|component",
            [(r"\b(?:consists?|comprises?|components?|represented|contains?|defined as)\b", 7)],
        ),
        (
            r"limitations?|goes wrong|drawback|fail|weakness",
            [(r"\b(?:limitations?|drawback|problem|fails?|failure|struggle\w*)\b", 8)],
        ),
    ]
    return [(re.compile(p, re.I), w) for cue, signals in rules if re.search(cue, query, re.I) for p, w in signals]


# Each keyword votes at most once, even when several of its synonyms occur.
CONCEPTS = [
    set(group.split())
    for group in (
        "memory retention recall",
        "agent assistant chatbot",
        "knowledge understanding information",
        "context background",
        "result finding outcome",
        "performance effectiveness",
        "retrieval lookup search",
        "model system",
        "task assignment",
        "response reply answer",
        "evaluation assessment measurement",
        "training learning",
        "example illustration demonstration",
        "method procedure process technique",
        "dataset collection corpus",
        "observation perception",
        "reasoning inference",
        "language linguistic",
        "practice experience",
        "interaction exchange",
        "instruction direction",
        "experiment trial",
        "question inquiry query",
        "different distinct",
        "benchmark test",
        "conversation dialogue chat",
        "generate produce",
        "user people person human",
        "accuracy correctness",
        "approach strategy",
        "previous earlier prior",
        "research study",
        "document text",
        "multiple several many",
        "participant subject person",
        "important significant",
        "cost expense",
        "action behavior",
        "skill ability capability",
        "structure organization",
        "error mistake failure",
    )
]


def keyword_groups(topic):
    match = re.search(r"\b\w+(?:,\s*\w+){2,}\b", topic)
    if not match:
        return []
    groups = []
    for token in re.findall(r"\w+", match.group().lower()):
        word = stem(token)
        groups.append({word}.union(*(g for g in CONCEPTS if word in g)))
    return groups


def technical_query(topic):
    """Map conversational verbs and measurement requests to research terminology."""
    expansions = (
        (r"before .*start|at the outset|prior to .*start", "initial memories initialization description"),
        (r"avatar|issue commands|actuat", "control actions software API environment"),
        (r"self[- ](?:assess|evaluat|review)|self[- ]crit", "reflection critique feedback insight impact"),
        (r"chain of|follow .*references", "multi-hop retrieval nested multiple sources"),
        (r"\bnon[- ]|apart from|excluding", "other tasks besides evaluation"),
        (r"how often|frequency of", "rate percentage usage"),
        (r"invoke|routines?", "call action workflow use"),
        (r"reporting|articulat|verbaliz", "explicit memory recall ability answer"),
        (r"recall budget|retrieval budget per|retrieval depth", "how many top-k retrieval parameter setting"),
        (r"annotations?|metadata fields", "attributes labels embedding"),
        (r"represented together|joint representation|pooling", "aggregate average vector representation"),
        (r"categories of|category of", "type score comparison performance table"),
        (r"input sizes?|input budgets?|input lengths?", "context lengths dataset token statistics table"),
        (r"grade answers|grading|answer quality", "evaluation metrics judge score"),
        (r"dimensions", "evaluation metrics criteria"),
    )
    extra = [terms for cue, terms in expansions if re.search(cue, topic, re.I)]
    return topic + " " + " ".join(extra) if extra else topic


class Ranker:
    def __init__(self, root, papers, pages):
        self.root = root
        self.catalog = [(p["paper_id"], p["short"], p["title"]) for p in papers]
        self.meta = {p["paper_id"]: p for p in papers}
        self.book = {}
        self.windows = defaultdict(list)
        for k, book in pages.items():
            for n, page in enumerate(book, 1):
                text = page.replace("\x02", "")
                self.book[k, n] = (text, text.lower())
                for start in range(0, len(text), 240):
                    part = text[start : start + 480]
                    if len(part) < 25:
                        continue
                    terms = words(part)
                    self.windows[k].append((n, start, terms, None))
                # Keep a second view at sentence boundaries. Long runs without
                # punctuation (including tables) still have the overlapping windows.
                start = 0
                for boundary in BREAK.finditer(text):
                    end = boundary.start()
                    if 40 <= end - start <= 640:
                        self.windows[k].append((n, start, words(text[start:end]), end))
                    start = boundary.end()
                if 40 <= len(text) - start <= 640:
                    self.windows[k].append((n, start, words(text[start:]), len(text)))
        self.multi_page = any(n > 1 for _, n in self.book)
        frequency = Counter(
            w for rows in self.windows.values() for _, _, tokens, end in rows if end is None for w in tokens
        )
        total = sum(end is None for rows in self.windows.values() for *_, end in rows)
        self.weight = {w: min(7, 2 + math.log(total / count)) for w, count in frequency.items()}
        # An environment name can identify the work even when the title is absent.
        counts = defaultdict(Counter)
        for (key, _), (_, low) in self.book.items():
            for term in set(re.findall(r"[a-z]{5,}", low)):
                counts[term][key] += 1
        self.dominant = {
            term: c.most_common(1)[0][0]
            for term, c in counts.items()
            if max(c.values()) >= 3 and max(c.values()) >= 0.65 * sum(c.values())
        }
        self.dense = None
        if (root / "chunks.json").is_file():
            try:
                self.dense = Dense(root)
            except (OSError, ValueError, ImportError, AttributeError, RuntimeError) as error:
                print("Semantic search unavailable", type(error).__name__)
        self.semantic = {}
        path = root / "semantic.json.gz"
        if path.exists():
            data = json.loads(gzip.decompress(path.read_bytes()))
            if data["sha256"] == hashlib.sha256((root / "search.json").read_bytes()).hexdigest():
                self.semantic = data

    def other_matches(self, q, shown):
        """Return additional sentences matching every concept in a named keyword list."""
        if not shown or q.count(",") < 2:
            return []
        keys, _, phrases = parse_query(q, self.catalog)
        if not keys or phrases:
            return []
        covered = defaultdict(list)
        for h in shown:
            covered[h["paper_id"], h["page"]].append(h["quote"])
        extra = []
        for scope, topic in aspects(q, self.catalog):
            concepts = keyword_groups(topic)
            if not 3 <= len(concepts) <= 12:
                continue
            for k in scope:
                for n in range(1, self.meta[k]["pages"] + 1):
                    page = self.book[k, n][0]
                    for sentence in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", page):
                        line = sentence.group()
                        if len(line) > 1300 or any(line in t for t in covered[k, n]):
                            continue
                        tokens = {stem(t) for t in re.findall(r"\b[a-z0-9]+\b", line.lower())}
                        if not all(tokens & equivalents for equivalents in concepts):
                            continue
                        quote = excerpt(page, sentence.start(), sentence.end())
                        covered[k, n].append(quote)
                        extra.append((0, self.meta[k], n, quote))
                        if len(extra) >= 60:
                            return extra
        return extra

    def find(self, q):
        ranked = self._find(q)
        keys, rest, phrases = parse_query(q, self.catalog)
        # Exact lookups and user-imposed restrictions must never widen silently.
        if re.search(r"\b\d{4}\.\d{4,5}\b|\bbetween\b.*(?:\u2026|\.{3})", q, re.I):
            return ranked
        if phrases and (not words(rest) or re.search(r"\b(?:exact|verbatim|literal|quote|phrase)\b", q, re.I)):
            return ranked
        if not phrases and len(keys) == 1 and not keyword_groups(rest) and words(rest):
            ranked = self.section_evidence(rest, ranked, keys[0])
        if len(self.catalog) == 1:
            if phrases and words(rest):
                ranked += self._find(re.sub(r'["\u201c\u201d]', "", q))
            ranked = self.context_windows(ranked)
            if keys or keyword_groups(rest):
                return ranked
            return self.section_evidence(q, ranked, self.catalog[0][0])
        if not q.rstrip().endswith("?") and not re.search(
            r"\b(?:who|whom|whose|where|when|which|what|how|did|do|does|was|were|are|is|both"
            r"|compare|related|influenc\w*|cites?|uses?|building on)\b",
            q,
            re.I,
        ):
            return ranked
        if re.search(r"\b(?:only|strictly|exclusively|limited to|within the paper|in this paper)\b", q, re.I):
            return ranked
        if keys and re.search(
            r"(?:^\s*in\s+|\b(?:according to|within|(?:from|in) the (?:paper|article))\s+)(?:"
            + "|".join(re.escape(self.meta[k]["short"]) for k in keys)
            + r")\b",
            q,
            re.I,
        ):
            return ranked
        if self.multi_page and (
            keyword_groups(rest)
            or len(keys) > 1
            or not keys
            or phrases
            or not re.search(
                r"\b(?:cites?|referenc\w*|builds? on|influenc\w*|based on|relies on|inspired"
                r"|follow.up|relat\w*|compare|other work|draws on|derived from|introduced by|adapted from)\b",
                q,
                re.I,
            )
        ):
            return ranked
        return self.follow_links(q, keys, ranked)

    def section_evidence(self, q, rows, scope):
        """Bring in relevant sections a lexical search can miss on broad questions."""
        terms_from_question = words(q)
        if not self.dense or not rows or not terms_from_question:
            return rows
        rules = [
            (
                r"dataset|data set|corpus|corpora|domain|languages?|training data|annotat|examples"
                r"|sample size|data source",
                r"\bdata\b|dataset|corpus|corpora|annotat|resource|language pair|collection",
            ),
            (
                r"compare|baselines?|sota|previous|outperform|performance|better|results?|score|accuracy",
                r"baseline|comparison|results?|evaluation|experiment",
            ),
            (
                r"architecture|algorithm|mechanism|approach|technique|embedding|model|method|steps?",
                r"approach|architect|model|method|framework|system|algorithm|embedding",
            ),
            (
                r"how many|how much|parameters?|setting|hardware|implement|trained|training",
                r"setup|setting|implementation|training|hyperparameter|experiment",
            ),
            (r"evaluat|metric|ablation|measur", r"evaluation|experiment|metric|ablation|results"),
            (r"challenge|drawback|limitation|fail|future|error", r"limitation|discussion|future|analysis|conclusion"),
        ]
        headings = [re.compile(pattern, re.I) for cue, pattern in rules if re.search(cue, q, re.I)]
        terms = terms_from_question - FRAMING
        if not headings and len(self.catalog) > 1:
            return rows
        promoted = []
        section_titles = {(k, n): title for k, n, _, title in self.dense.locations}
        for key, n, pos, score in self.dense.rank(q, [scope]).get(scope, []):
            if score < 0.4:
                continue
            title = section_titles.get((key, n), "")
            evidence = any(p.search(title) for p in headings)
            overview = bool(re.search(r"introduct|abstract", title, re.I))
            text = self.book[key, n][0]
            overlap = len(words(title) & terms)
            if not (evidence or overview or overlap):
                continue
            quote = text if len(text) <= 2000 else excerpt(text, max(0, pos - 570), min(len(text), pos + 570))
            promoted.append((score + 0.07 * evidence + 0.035 * overlap, self.meta[key], n, quote))
        # Preserve the best direct hits, then interleave independent section evidence.
        result = list(rows)
        used = set()
        for row in sorted(promoted, key=lambda r: -r[0]):
            page = row[1]["paper_id"], row[2]
            if page in used or any((m["paper_id"], n) == page for _, m, n, _ in result[: 3 + 2 * len(used)]):
                continue
            used.add(page)
            result.insert(1 + 2 * len(used), row)
            if len(used) == 3:
                break
        candidates = self.context_windows(result) if used else rows
        # Named-paper retrieval in a library has direct matches and per-source
        # quotas. A passage-only model can demote those exact matches.
        if len(self.catalog) > 1:
            return candidates
        return combine_ranks(self.root, q, candidates, section_titles)

    def context_windows(self, rows):
        # Preserve complete short sections and avoid spending multiple slots on them.
        seen = set()
        out = []
        for score, meta, n, line in rows:
            k = meta["paper_id"]
            text = self.book[k, n][0]
            if len(text) <= 2000:
                line = text
            if (k, n, line) not in seen:
                out.append((score, meta, n, line))
                seen.add((k, n, line))
        return out

    def follow_links(self, q, keys, ranked):
        """Resolve mentions as starting nodes. Seek another source answering the remaining relation."""
        terms = (
            words(q)
            - FRAMING
            - words("who whose both where when also following same does did other during these those")
        )
        if not terms and not keys:
            return ranked

        def normalize(text):
            return " ".join(re.findall(r"\w+", html.unescape(text).casefold().replace("&", " and ")))

        question = normalize(q)
        labels = {}
        for k, short, title in self.catalog:
            variants = {short, title, re.sub(r"\s*\([^)]*\)$", "", title)}
            labels[k] = [
                re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I)
                for name in {normalize(v) for v in variants}
                if len(name.strip()) >= 3 and words(name)
            ]
        named = set(keys)
        named.update(k for k, pats in labels.items() if any(p.search(question) for p in pats))
        direct = {}

        doc_terms = defaultdict(set)
        sections = {}
        for (k, n), (_text, low) in self.book.items():
            matched = terms & words(low)
            doc_terms[k].update(matched)
            sections[k, n] = normalize(low)
            score = sum(self.weight.get(t, 5) for t in matched)

            if k not in direct or score > direct[k][0]:
                direct[k] = (score, n)
        for k in direct:
            title_terms = words(self.meta[k]["title"])
            score, n = direct[k]
            direct[k] = (score + 8 * len(title_terms & terms) + 50 * (k in named), n)
        if not direct or (not named and not ranked and max(v[0] for v in direct.values()) < 10):
            return ranked
        ordered = sorted(direct, key=lambda k: -direct[k][0])
        seeds = named or set(ordered[:1])
        # Only follow explicit cross references or strong lexical overlap.
        linked = {}
        edges = {}
        # Page-level links permit a secondary source to be found even if its
        # name occurs only in a separate paragraph of the first work.
        for seed in seeds:
            for k in ordered:
                if k in seeds:
                    continue
                for a, b in ((seed, k), (k, seed)):
                    pages = [
                        n for (doc, n), text in sections.items() if doc == a and any(p.search(text) for p in labels[b])
                    ]
                    if pages:
                        edges[a, b] = max(pages, key=lambda n: len(terms & words(sections[a, n])))
        for k in ordered:
            if k in seeds:
                continue
            score, n = direct[k]
            best = 0
            for seed in seeds:
                forward = (seed, k) in edges
                reverse = (k, seed) in edges
                gain = sum(self.weight.get(t, 5) for t in doc_terms[k] - doc_terms[seed])
                # Distinctive shared names can bridge aliases and shortened titles.
                common = words(sections[seed, direct[seed][1]]) & words(sections[k, n]) - terms
                rare = sum(1 for word in common if len(word) >= 5 and self.weight.get(word, 0) >= 4)
                best = max(best, 36 * forward + 22 * reverse + gain + 3 * min(3, rare))
            if best >= 18 or score >= 8 or (score > 0 and best > 0):
                linked[k] = score + best
        primary = {}
        for row in ranked:
            primary.setdefault(row[1]["paper_id"], row)

        def passage(k):
            if k in primary:
                return primary[k]
            score, n = direct[k]
            text = self.book[k, n][0]
            window = max(((len(ts & terms), -pos) for pn, pos, ts, _ in self.windows[k] if pn == n), default=(0, 0))[1]
            window = -window
            return score, self.meta[k], n, excerpt(text, window, min(window + 480, len(text)))

        order = [k for k in ordered if k in seeds]
        targets = sorted(linked, key=lambda k: -linked[k])
        if self.multi_page:
            # Supplement a named relationship only when there is a real
            # reference in at least one direction. Preserve the cited page.
            additions = []
            for target in targets:
                seed = next((a for a in order if (a, target) in edges or (target, a) in edges), None)
                if not seed or target in primary:
                    continue
                a, b = (seed, target) if (seed, target) in edges else (target, seed)
                n = edges[a, b]
                text = self.book[a, n][0]
                pos = max(
                    (
                        (len(ts & terms), -start)
                        for pn, start, ts, _ in self.windows[a]
                        if pn == n and any(p.search(normalize(text[start : start + 480])) for p in labels[b])
                    ),
                    default=(0, 0),
                )[1]
                if not any(
                    m["paper_id"] == a and page == n and any(p.search(normalize(line)) for p in labels[b])
                    for _, m, page, line in ranked[:6]
                ):
                    additions.append((0, self.meta[a], n, excerpt(text, -pos, min(len(text), 480 - pos))))
                if b == target:
                    additions.append(passage(target))
                break
            return self.context_windows(ranked[:3] + additions + ranked[3:]) if additions else ranked
        order.extend(targets[:4])
        # A reference can be a person, organisation or alias shared with
        # a relevant source even when neither title names the other.
        entities = {}
        for k in direct:
            entities[k] = {
                name.casefold() for name in re.findall(r"\b[A-Z][a-zA-Z]{3,}\b", self.book[k, direct[k][1]][0])
            }
        counts = Counter(name for names in entities.values() for name in names)
        anchors = set(order[:3])
        titles = {k: words(self.meta[k]["title"]) for k in direct}
        bridge = {}
        for k in direct.keys() - set(order):
            for anchor in anchors:
                # A bridge must connect to a single source through a
                # distinctive title or two independent proper-name tokens.
                common = {word for word in entities[k] & entities[anchor] if counts[word] == 2 and word not in terms}
                named_link = common & (titles[anchor] | titles[k])
                if len(common) >= 2 or named_link:
                    if anchor not in seeds and len(common) < 2:
                        continue
                    score = 2 * len(named_link) + len(common) + direct[k][0] / 50
                    bridge[k] = max(bridge.get(k, 0), score)

        if self.dense and seeds and terms:
            # Ask again with context from the leading source. Require semantic
            # relevance rather than blindly accepting every remaining source.
            first = order[0]
            anchor = sections[first, direct[first][1]]
            query = q + " " + anchor[:300]
            semantic = self.dense.rank(query, []).get(None, [])
            for k, _, _, sim in semantic:
                if k not in order and sim >= 0.50 and len(order) < len(seeds) + 6:
                    order.append(k)
        linked_rows = [passage(k) for k in order] + ranked
        present = {row[1]["paper_id"] for row in linked_rows}
        for k in sorted(bridge, key=lambda x: (-bridge[x], x))[:1]:
            if k not in present:
                linked_rows.append(passage(k))
        return self.context_windows(linked_rows)

    def _find(self, q):
        # Resolve fragments around an omission before interpreting embedded quotes
        # or method names as additional filters.
        gap = re.search(r"\bbetween\s+(.+?)\s+(?:\u2026|\.{3})\s+(.+?)\??$", q, re.I)
        if gap and min(map(len, gap.groups())) >= 5:
            scope = parse_query(q[: gap.start()], self.catalog)[0]
            left, right = (v.lower() for v in gap.groups())
            matches = []
            for (key, n), (page, low) in self.book.items():
                if scope and key not in scope:
                    continue
                a = low.find(left)
                while a >= 0:
                    b = low.find(right, a + len(left), a + len(left) + 800 + len(right))
                    if b >= 0 and b + len(right) - a <= 1300:
                        matches.append((a - b, self.meta[key], n, excerpt(page, a, b + len(right))))
                    a = low.find(left, a + 1)
            if matches:
                return sorted(matches, key=lambda row: -row[0])
        keys, rest, phrases = parse_query(q, self.catalog)
        if any(x not in self.meta for x in re.findall(r"\b\d{4}\.\d{4,5}\b", rest)):
            return []
        candidates = []
        if phrases:
            for i, phrase in enumerate(phrases):
                scope = keys
                if len(keys) == len(phrases) > 1:
                    scope = [keys[i]]
                needle = max(re.findall(r"[a-z0-9]+", phrase.lower()), key=len, default="")
                pattern = literal(phrase)
                for (k, n), (text, low) in self.book.items():
                    if (scope and k not in scope) or needle not in low:
                        continue
                    m = pattern.search(text)
                    if m:
                        candidates.append((1, k, n, excerpt(text, m.start(), m.end())))
        else:
            terms = words(rest)
            if not terms:
                for k in keys:
                    text = self.book[k, 1][0]
                    abstract = re.split(r"\babstract\b[\s.:?-]*", text, maxsplit=1, flags=re.I)[-1]
                    for line in BREAK.split(abstract)[:8]:
                        if 35 <= len(line) <= 600 and line.endswith((".", "!", "?")):
                            candidates.append(
                                (
                                    1
                                    + 2 * int(line.count("(" + self.meta[k]["short"] + ")") > 0)
                                    + int(self.meta[k]["short"].lower() in line.lower()),
                                    k,
                                    1,
                                    line,
                                )
                            )
            else:
                facets = aspects(q, self.catalog)
                if not keys and len(facets) > 1 and re.search(r"\b(?:its|their|it|they)\b", rest, re.I):
                    facets.insert(0, ([], rest))
                if not keys:
                    implied = {
                        self.dominant[w.lower()]
                        for w in re.findall(r"\b[A-Z][a-z]{4,}\b", rest)
                        if w.lower() in self.dominant
                    }
                    if len(implied) == 1:
                        facets.insert(0, (list(implied), rest))
                for scope, topic in facets:
                    # Comma-separated search terms carry no sentence-level semantics.
                    listing = bool(re.search(r"\b\w+,\s*\w+,\s*\w+\b", topic))
                    if not listing:
                        topic = technical_query(topic)
                    if not scope and len(self.catalog) == 1:
                        scope = [self.catalog[0][0]]
                    rows = self.rank(scope, words(topic), topic, listing)
                    by_source = defaultdict(list)
                    for row in rows:
                        by_source[row[1] if scope else None].append(row)
                    if (
                        not listing
                        and self.dense
                        and ((rows and len(words(topic)) >= 2) or (len(self.catalog) == 1 and words(topic)))
                    ):
                        query = topic
                        for key, neighbors in self.dense.rank(query, scope).items():
                            if key in by_source or len(self.catalog) == 1:
                                by_source[key] = self.fuse(by_source[key], neighbors)
                    # Equal rank across topics gets equal priority regardless of query length.
                    for group in by_source.values():
                        candidates.extend((-i, *row[1:]) for i, row in enumerate(group))
        groups = defaultdict(list)
        seen = set()
        for score, k, n, line in sorted(candidates, key=lambda row: -row[0]):
            if (k, n, line) in seen:
                continue
            seen.add((k, n, line))
            groups[k if keys else None].append((score, self.meta[k], n, line))
        if len(keys) > 1 and not phrases and words(rest):
            for key, group in groups.items():
                if any(len(scope) > 1 for scope, _ in facets):
                    self.add_overview(key, group)
                    self.direct_comparison(key, keys, group)
        if len(keys) == 1 and not phrases and groups.get(keys[0]):
            self.add_definition(keys[0], rest, q, groups[keys[0]])
        return [
            group[i]
            for i in range(max(map(len, groups.values()), default=0))
            for group in groups.values()
            if i < len(group)
        ]

    def add_definition(self, key, topic, question, group):
        """Supplement conceptual questions with a cited definition from another source."""
        if not re.search(r"\b(?:parts|components|architecture|functions|consist|imitate|modeled)\b", topic, re.I):
            return
        if re.search(
            r"\b(?:in|paper|according|only|original|from|exclusively|page|authors?)\b|\d{4}\.\d+", question, re.I
        ):
            return
        name = re.escape(self.meta[key]["short"])
        definition = re.compile(r"\b" + name + r"\s*(?:\([^()]{1,110}\d{4}[a-z]?\)|\[\d+\])\s+is (?:a|an|the)\b", re.I)
        best = None
        for (other, n), (text, low) in self.book.items():
            if other == key or self.meta[key]["short"].lower() not in low:
                continue
            for match in definition.finditer(text):
                body = text[match.start() : match.end() + 850]
                if not re.search(r"\b(?:component|module|part|stage|function)s\b", body, re.I):
                    continue
                overlap = words(topic) & words(body)
                # A definition must describe the requested concept or its technical synonym.
                conceptual = re.search(r"brain|neuro|cognit", topic, re.I) and re.search(
                    r"brain|neuro|cognit", body, re.I
                )
                if not (overlap - FRAMING or conceptual):
                    continue
                candidate = (
                    len(overlap) + int(bool(conceptual)),
                    other,
                    n,
                    excerpt(text, match.start(), match.start() + len(body)),
                )
                if not best or candidate > best:
                    best = candidate
        if best and len(group) >= 3:
            _, other, n, line = best
            group.insert(4, (group[3][0] if len(group) > 3 else group[-1][0], self.meta[other], n, line))

    def direct_comparison(self, key, keys, group):
        """Prioritize sentences explicitly contrasting another named work."""
        aliases = [re.escape(self.meta[k]["short"]) for k in keys if k != key and self.meta[k]["short"]]
        if not aliases:
            return
        name = r"\b(?:" + "|".join(aliases) + r")\b"
        contrast = r"\b(?:unlike|in contrast to|compared (?:to|with)|different from|whereas|outperforms?)\b"
        pattern = re.compile(contrast + r"[^.!?]{0,65}" + name, re.I)
        for (k, n), (text, _) in self.book.items():
            if k != key:
                continue
            match = pattern.search(text)
            if not match:
                continue
            if any(n == row[2] and match.group() in row[3] for row in group[:5]):
                return
            quote = excerpt(text, max(0, match.start() - 200), min(len(text), match.end() + 500))
            group.insert(3, (0, self.meta[key], n, quote))
            return

    def add_overview(self, key, group):
        text = self.book[key, 1][0]
        label = re.search(r"\babstract\b[\s.:?-]*", text, re.I)
        if not label:
            return
        start = label.end()
        end = re.search(r"\b(?:1\s+)?introduction\b", text[start:], re.I)
        stop = min(start + 1800, start + end.start() if end else len(text))
        summary = text[start:stop].strip()
        if len(summary) < 100:
            return
        # Avoid duplicating a passage already covered by the overview.
        group[:] = [r for r in group if r[2] != 1 or r[3][len(r[3]) // 3 : 2 * len(r[3]) // 3] not in summary]
        group.insert(min(1, len(group)), (0, self.meta[key], 1, summary))

    def fuse(self, rows, neighbors):
        """Combine passage ranks and coalesce overlapping spans within one PDF page."""
        spans = []
        for index, (_, key, n, quote) in enumerate(rows[:24]):
            start = self.book[key, n][0].find(quote)
            spans.append([1 / (4 + index) + (1 if index == 0 else 0), key, n, start, start + len(quote)])
        for i, (key, n, pos, similarity) in enumerate(neighbors):
            text = self.book[key, n][0]
            if similarity < 0.38:
                continue
            quote = excerpt(text, max(0, pos - 655), min(len(text), pos + 655))
            start = text.find(quote, max(0, pos - 970))
            end = start + len(quote)
            bonus = 0.9 / (4 + i)
            match = next(
                (
                    row
                    for row in spans
                    if row[1:3] == [key, n]
                    and min(end, row[4]) - max(start, row[3]) >= 300
                    and max(end, row[4]) - min(start, row[3]) <= 1650
                ),
                None,
            )
            if match:
                match[0] += bonus
                match[3] = min(start, match[3])
                match[4] = max(end, match[4])
            else:
                spans.append([bonus, key, n, start, end])
        chosen = []
        ranges = defaultdict(list)
        for score, k, n, a, b in sorted(spans, reverse=True):
            if any(min(b, hi) - max(a, lo) > 0.55 * min(hi - lo, b - a) for lo, hi in ranges[k, n]):
                continue
            ranges[k, n].append((a, b))
            chosen.append((score, k, n, self.book[k, n][0][a:b]))
        return chosen

    def rank(self, keys, terms, rest, listing=False):
        # Keep technical names in the evidence. Ordinary hyphenated adjectives
        # are soft clues and need not appear verbatim.
        anchors = re.findall(r"\b(?:[A-Z][a-z]+[A-Z]\w*|[A-Z][A-Za-z0-9]+(?:-[\w]+)+)\b", rest)
        anchors = [a.lower() for a in anchors if a.lower() not in STOP]
        terms = terms - FRAMING or terms
        related = set()
        # Translate high-level research vocabulary into index terms.
        for cue, concepts in [
            (r"entire|all earlier|whole history", "history context long conversation"),
            (r"memory dimensions|skills assessed|capabilities evaluated|grade answers", "evaluation metrics abilities"),
            (r"distant events|reducing .*relevance", "recency decay"),
            (r"graph entry", "query linking"),
            (r"\bencode\b", "representation components"),
        ]:
            if re.search(cue, rest, re.I):
                rest += " " + concepts
                terms = terms | words(concepts)
        # Do not require a user to know the author's technical vocabulary.
        for cue, expansion in (
            (
                r"\b(?:model|llm)\b.{0,60}\b(?:power\w*|sampl\w*|random\w*|version|implementation)\b",
                "temperature decoding parameter configuration implementation",
            ),
            (
                r"\b(?:hardware|device|mobile|watch|glasses|sensor|headset|phone)\b",
                "wearable deployment device application",
            ),
            (r"\b(?:by hand|themselves|manually|handwritten)\b", "manual manually crafted human expert"),
            (
                r"\b(?:tried|besides|beyond|generalize|other than)\b",
                "extension extend additional generalization transfer domain",
            ),
            (
                r"\b(?:measured against|alternatives?|competing|compared against)\b",
                "comparison baseline competitor experiment",
            ),
            (r"\b(?:relate|linked|linking|connect\w*)\b.{0,50}\bgraph\b", "entity relation extraction linking mapping"),
        ):
            if re.search(cue, rest, re.I):
                related.update(words(expansion) - terms)
        for concept in (
            "latency runtime speed time overhead",
            "accuracy performance score precision recall metric",
            "evaluate evaluation benchmark test experiment",
            "method approach technique mechanism strategy",
            "failure limitation error drawback challenge",
            "training train tune learn finetune",
            "store save write retain record storage",
            "retrieve search lookup fetch retrieval",
            "summarize compress compression summary condense",
            "cost budget expense price",
            "chat conversation dialogue interaction discussion",
            "human people person user manual manually",
            "character participant agent persona individual",
            "setting hyperparameter configuration parameter",
            "random randomness stochastic temperature sampling",
            "game simulation environment simulator",
            "size amount count quantity total number",
            "huge large lengthy long extended extensive",
            "find finding locate locating identify search retrieve",
            "text context document input",
            "paragraph passage fragment segment",
            "long duration period length span",
            "context input prompt token window",
            "assistant chatbot bot companion",
            "improve gain increase better outperform",
            "decrease reduce lower reduction drop decline",
            "demonstration example sample instance",
            "dataset corpus collection data",
            "architecture design component structure",
            "critique feedback criticism reflection",
            "write generate produce create",
            "tool library software framework package",
            "starting initial initialize initialization",
            "reason explanation rationale reasoning",
            "lesson experience insight knowledge",
            "judge rating assessment evaluation grader",
            "strategy policy action decision",
            "remove ablation without exclude disable",
            "retention retain memory memorize recall remembering",
            "retrieval retrieve retrieved fetching recover search lookup",
            "query question ask inquiry prompt",
            "dialogue chat conversation conversational interaction",
            "reply respond response answer output",
            "effectiveness performance evaluation quality accuracy success",
            "information knowledge fact detail content",
            "observation perception environment sensory",
            "experimental experiment trial empirical",
            "inference rationale reasoning thought thinking",
            "example demonstration illustration exemplar",
            "task goal objective assignment problem",
            "method algorithm procedure approach technique",
            "agent assistant autonomous",
            "experience trajectory episode history",
            "update edit revise modify change",
            "deletion delete remove discard forget forgetting",
            "result finding outcome measurement",
            "token length limit capacity maximum",
            "reward feedback reinforcement optimization",
            "multiple several diverse variety diversity",
            "failure mistake error incorrect",
            "merge merging combine combining fusion aggregate aggregation",
            "semantics meaning similarity similar cluster group related association",
            "structure layout organization hierarchy organize format representation",
            "biological brain neuroscience neural cognition cognitive",
            "device hardware wearable mobile sensor application deployment",
            "annotation annotate human manual manually handcrafted expert",
            "memory store retain retention remember consolidation persistence",
            "knowledge graph node edge relation entity triple link linking",
            "decay forgetting importance recency relevance temporal",
            "parameter configuration hyperparameter setting implementation",
            "shortcoming challenge limitation lost failure drawback",
            "baseline alternative competitor comparison compare",
            "insight lesson feedback guideline advice tip",
            "helpful empathy empathic support emotional psychological",
            "embodied environment simulation sandbox virtual world",
        ):
            synonyms = words(concept)
            if synonyms & terms:
                related.update(synonyms - terms)
        boosts = defaultdict(float)
        for w in terms:
            for r, j in enumerate(self.semantic.get("postings", {}).get(w, ())):
                k, n, c = self.semantic["locations"][j]
                boosts[k, n, c // 240] += 3 / (1 + r / 12)
        concepts = keyword_groups(rest) if listing else []
        exact = (
            set(re.findall(r"\b\w+\b", re.search(r"\b\w+(?:,\s*\w+){2,}\b", rest).group().lower()))
            if listing
            else set()
        )
        intent = [] if listing else intent_signals(rest)
        ranked = []
        windows = ((key, *row) for key in (keys or self.windows) for row in self.windows[key])
        for k, n, start, tokens, end in windows:
            matched = terms & tokens
            boost = boosts.get((k, n, start // 240 + 1), 0)
            extra = related & tokens
            if listing and sum(bool(tokens & group) or bool(group & STOP) for group in concepts) >= 3:
                raw = re.findall(r"\b[a-z0-9]+\b", self.book[k, n][1][start : end or start + 480])
                literal_terms = set(raw)
                tokens = tokens | {stem(t) for t in literal_terms}
                coverage = sum(bool(tokens & group) for group in concepts)
            else:
                coverage = 0
            strong = coverage >= 3
            if not strong and not matched and not (boost > 3 or (keys and (extra or intent))):
                continue
            if (
                not strong
                and len(matched) < min(2, len(terms))
                and not boost
                and not keys
                and not (intent and extra and matched)
            ):
                continue
            text = self.book[k, n][0]
            part = text[start : end or start + 480]
            if anchors and not any(a in part.lower() for a in anchors):
                continue
            score = sum(self.weight.get(w, 7) for w in matched) + boost + min(5, 1.4 * len(extra))
            if listing:
                score += 12 * len(matched)
                if strong:
                    score += 160 * coverage + (75 if end is not None else 0) + 12 * len(literal_terms & exact)
            if end is not None:
                # Prefer concentrated matches to unrelated mentions spanning paragraphs.
                score += min(18, len(matched) ** 2) + min(3, len(extra)) if len(matched) >= 2 else 0
            elif len(matched) > 1:
                score += 2 * max(len(words(sentence) & matched) for sentence in BREAK.split(part))
            if re.search(r"\b(?:how many|how much|percent|rate|score)\b", rest, re.I):
                score += 4 * bool(re.search(r"\d", part))
            if any(words(code) & terms for code in re.findall(r"\b[\w-]+-\d{2,}\b", part)):
                score += 22 if "model" in terms else 10
            score += 1.5 * bool(re.search(r"\d+(\.\d+)?%", part))
            score -= min(10, 2 * len(re.findall(r"et al\.|https?://|arXiv:", part)))
            if terms & {"metric", "measure", "evaluation", "evaluate", "score", "measured"} and re.search(
                r"\b(?:metrics?|measures?)\b", part, re.I
            ):
                score += 5 + 6 * bool(
                    re.search(r"\b(?:we|our)\b.{0,60}\b(?:report|use|employ|adopt|compute|evaluate)\b", part, re.I)
                )
            if intent:
                score += sum(weight for pattern, weight in intent if pattern.search(part))
            ranked.append((score, k, n, start, end or min(len(text), start + 480)))
        results = []
        starts = defaultdict(list)
        for score, k, n, start, end in sorted(ranked, reverse=True):
            previous = starts[k, n]
            if len(previous) >= 2 or any(lo <= (start + end) // 2 <= hi for lo, hi in previous):
                continue
            text = self.book[k, n][0]
            # Include the neighboring qualification or result even for a short matching sentence.
            pad = max(0, (1040 - (end - start)) // 2)
            quote = excerpt(text, max(0, start - pad), min(len(text), end + pad))
            left = text.find(quote, max(0, start - pad - 310))
            previous.append((left, left + len(quote)))
            results.append((score, k, n, quote))
        return results
