"""Question-conditioned evidence selection for the hosted reader."""

import re
from collections import defaultdict

from passages import aspects, excerpt, parse_query
from ranking import load_pair_model, words


def sentences(text):
    for part in re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<=[.?!])\s+(?=[A-Z0-9])", text):
        part = re.sub(
            r"^(?:\d+(?:\.\d+)*\s+(?:[A-Z][\w-]*\s+){1,6}){1,3}(?=We |An |The |Our |In this )", "", part.strip()
        )
        if len(part) > 310:
            pieces = re.split(r"(?<=[,;:])\s+", part)
            line = ""
            for piece in pieces:
                if len(line) + len(piece) > 305 and line:
                    yield line
                    line = ""
                line = (line + " " + piece).strip()
            yield line
        else:
            yield part


def intent(question):
    """Translate relations into alternate retrieval cues, keeping the original question."""
    cues = [
        (
            r"(?:no longer fit|won.t fit|too (?:long|large)|exceed|runs? out|overflow|fills? up)",
            r"prompt|conversation|context|memory",
            "context window capacity eviction flush summarization",
        ),
        (
            r"reuse|again|next time|previously|earlier|before|already",
            r"store|retriev|find|save|look up|recall",
            "library indexing retrieval description relevant search",
        ),
        (
            r"mistake|went wrong|failed|failure",
            r"avoid|learn|repeat|attempt|improve",
            "feedback verbal reflection trial errors",
        ),
    ]
    return " ".join(
        hint
        for trigger, subject, hint in cues
        if re.search(trigger, question, re.I) and re.search(subject, question, re.I)
    )


def select(reader, question, rows, limit, *, diagnostics=None):
    """Keep full source windows for synthesis and bind displayed quotes to exact spans."""
    keys, rest, phrases = parse_query(question, reader.catalog)
    if phrases or not words(rest) or re.search(r"\.\.\.|…|\b\d{4}\.\d{4,5}\b", question):
        return [(row, None) for row in rows[:limit]]
    if re.search(r"\w+,\s*\w+,\s*\w+", rest) and "?" not in question:
        return [(row, None) for row in rows[:limit]]
    pair = load_pair_model(reader.root)
    if not pair:
        return [(row, None) for row in rows[:limit]]
    import numpy as np

    model, tokenizer = pair
    facets = aspects(question, reader.catalog)
    cache = {}

    def relevance(query, line):
        if (query, line) not in cache:
            ids = tokenizer.encode(query, line)
            x = np.array([ids.ids], dtype=np.int64)
            cache[query, line] = float(
                model.run(
                    None,
                    {
                        "input_ids": x,
                        "attention_mask": np.ones_like(x),
                        "token_type_ids": np.array([ids.type_ids], dtype=np.int64),
                    },
                )[0][0][0]
            )
        return cache[query, line]

    # Keep each source's slots when the question explicitly compares works.
    hints = intent(question)
    # Search the intact relation even when lexical candidates missed the vocabulary.
    # Avoid widening literal, identifier and explicit multi-source requests.
    if reader.dense and len(keys) <= 1 and len(words(rest)) >= 2 and ("?" in question or hints):
        neighbors = reader.dense.rank(rest + " " + hints, keys).get(keys[0] if keys else None, [])
        if neighbors:
            overlap = max((len(words(rest) & words(row[3])) for row in rows[:limit]), default=0)
            if neighbors[0][3] < 0.55 and overlap < 2 and len(words(rest)) >= 3 and diagnostics is not None:
                diagnostics["weak"] = True
            if not rows or hints:
                added = []
                for k, n, pos, sim in neighbors[:5]:
                    if sim < 0.67:
                        continue
                    page = reader.book[k, n][0]
                    line = excerpt(page, max(0, pos - 600), min(len(page), pos + 600))
                    if not any(m["paper_id"] == k and pn == n and line in body for _, m, pn, body in rows[:limit]):
                        added.append((sim, reader.meta[k], n, line))
                rows = rows[:limit] + added
    if hints and len(keys) == 1:
        key = keys[0]
        related = reader.find(reader.meta[key]["short"] + " " + hints)
        rows = (
            rows[:limit] + [r for r in related if r[1]["paper_id"] == key and r not in rows[:limit]][:4] + rows[limit:]
        )
    headings = {(k, n): title for k, n, _, title in reader.dense.locations} if reader.dense else {}
    # Resolve cross-references in compact sources. A linked source often
    # describes the subject only once, before switching to pronouns.
    names = {}
    if not reader.multi_page:
        for _, m, _, _ in rows[:limit]:
            name = re.sub(r"\s*\([^()]*\)$", "", m["short"]).casefold()
            if len(name) >= 4:
                names[m["paper_id"]] = name
    alternates = {}
    groups = defaultdict(list)
    slots = []
    for index, row in enumerate(rows[: limit + 5] if hints and len(keys) <= 1 else rows[:limit]):
        _, meta, _, body = row
        key = meta["paper_id"]
        group = key if keys else None
        slots.append(group)
        topics = [topic for scope, topic in facets if not scope or key in scope]
        query = " ".join(topics or [rest]).strip() or question
        terms = words(query) - words(meta["short"])
        options = [s for s in sentences(body) if (18 if names else 25) <= len(s) <= 310 and s in body]
        first = next(
            (
                s
                for s in options
                if not re.fullmatch(r"[\w\s-]+ \.", s) and s.rstrip(" .").casefold() != meta["short"].casefold()
            ),
            None,
        )
        if names and first:
            options = options[options.index(first) :]
        links = [title for doc, title in names.items() if doc != key and title in body.casefold()]

        def literal(s, terms=terms):
            return len(terms & words(s)) + 0.75 * len(words(hints) & words(s))

        original_options = options
        options = sorted(options, key=literal, reverse=True)[:12]
        choices = []
        best = None
        score = -100
        # Section headings help choose among leading passages. For supporting
        # evidence, prefer the sentence itself over a repeated heading.
        heading = headings.get((key, row[2]), "").split(" > ")[-1]
        prefix = meta["short"] if names else (heading if index < 3 and not hints else "")
        for line in options:
            context = (prefix[:100] + " " + line) if prefix and prefix.casefold() not in line.casefold() else line
            value = relevance(query + " " + hints, context) + min(5, literal(line)) * 2.4
            if names and first == line:
                value += 4
            if any(title in line.casefold() for title in links):
                value += 4
            if (
                names
                and re.search(
                    r"\b(?:born|older|younger|birth|died|death|when|year|earlier|later|first)\b", question, re.I
                )
                and re.search(r"\b(?:1\d{3}|20\d\d)\b", line)
            ):
                value += 2
            if (
                names
                and re.search(r"\b(?:how many|how much|percent|accuracy|score)\b", question, re.I)
                and re.search(r"\b\d+(?:[.,]\d+)?%?", line)
            ):
                value += 1.5
            if re.search(
                r"https?://|arXiv preprint|\bProceedings of\b|\beditors,|\b(?:19|20)\d\d\. \[\d+\]|"
                r"\bAnnual Conference\b",
                line,
                re.I,
            ):
                value -= 12
            if re.search(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){6,}|[=_]{2,}", line):
                value -= 12
            # Distinguish identification, exclusion and mechanism questions.
            if (
                re.search(r"\b(?:which|what)\b.{0,36}\b(?:model|encoder|api)\b", question, re.I)
                and re.search(r"\b[\w]+(?:-[\w]+)+-\d+\b|\b[A-Z]{2,}-?\d+\b", line)
                and literal(line)
            ):
                value += 14
            if re.search(r"\bwithout\b", query, re.I) and re.search(
                r"\b(?:not|without|instead of|rather than)\b", line, re.I
            ):
                value += 9
            if (
                re.search(r"\bhow\b", query, re.I)
                and re.search(r"\b(?:accuracy|score|performance)\b", line, re.I)
                and not re.search(r"well|accurac|score|perform", query, re.I)
            ):
                value -= 5
            if line.endswith("?") or re.search(r"^(?:[A-Z]\.)?\d+\.\d+\)|\b(?:Fig|Sec)\.$", line):
                value -= 6
            if not line.endswith((".", "!", "?")):
                value -= 1.5
            if re.search(r"[_=].*[_=]|\. - |^\d+\) [A-Z]|[a-z][A-Z][a-z]+ \(", line) and not re.search(
                r"code|prompt|instruction", query, re.I
            ):
                value -= 9
            if (
                re.search(r"\b(?:which|what)\b", query, re.I)
                and re.search(r"\b(?:turn|convert|transform)\w*\b", query, re.I)
                and re.search(r"\b(?:convert|turn|transform|map)\w*\b.*\b(?:into|to)\b", line, re.I)
            ):
                value += 5
            if terms & words(line):
                choices.append((value, line))
            if value > score:
                score, best = value, line
        # Resolve a dependent sentence only when its antecedent fits in
        # the same short, verbatim quote. Never join non-adjacent spans.
        if best and len(best) < 245 and (names or len(reader.catalog) > 1):
            pos = original_options.index(best)
            dependent = (
                r"^(?:He|She|It|They|His|Her|Its|Their|This|These|That|Those|The latter|In contrast|However|Such)\b"
            )
            for neighbor in (pos - 1, pos + 1):
                if not 0 <= neighbor < len(original_options):
                    continue
                left, right = original_options[min(pos, neighbor)], original_options[max(pos, neighbor)]
                if not re.search(dependent, right) or not left.endswith((".", "!", "?")):
                    continue
                pair_text = left + " " + right
                if len(pair_text) > 300 or pair_text not in body:
                    continue
                other = original_options[neighbor]
                if neighbor < pos or (words(other) - words(best)) & terms or any(t in other.casefold() for t in links):
                    best = pair_text
                    break
        heading = headings.get((key, row[2]), "")
        if re.search(
            r"\b(?:full prompt|instructions|prompt template|example prompts?|pseudocode|references)\b", heading, re.I
        ) and not re.search(r"\b(?:prompts?|instructions|example|code|references)\b", question, re.I):
            score -= 12
        if re.search(r"\bhow\b", query, re.I) and re.search(r"\b(?:methods?|approach|architecture)\b", heading, re.I):
            score += 1.5
        alternates[index] = sorted(choices, reverse=True)
        groups[group].append((score, index, row, best))
    # A single sentence score cannot compare the value of separate reasoning
    # hops. Keep the original source slots and complete primary windows.
    result = []
    seen = set()
    for slot in slots[:limit]:
        group = groups[slot]
        if hints and len(keys) <= 1:
            pick = max(group, key=lambda item: item[0] + 3 / (1 + item[1]))
        elif len(facets) == 1:
            # Reorder within the leading three, never evict a supporting source.
            front = [item for item in group if item[1] < 3]
            pick = max(front, key=lambda item: item[0] + 9 / (1 + item[1])) if front else group[0]
        else:
            pick = group[0]
        group.remove(pick)
        _, index, row, best = pick
        location = (row[1]["paper_id"], row[2], best or row[3])
        if location in seen:
            # Overlapping windows can share a best sentence but support
            # different facts. Keep a distinct verbatim match when possible.
            best = next(
                (
                    line
                    for _, line in alternates[index]
                    if not any(doc == location[0] and n == location[1] and line in quote for doc, n, quote in seen)
                ),
                None,
            )
            if not best:
                continue
            location = (*location[:2], best)
        seen.add(location)
        result.append((row, best))
    query_terms = words(question)
    return [(row, complete_focus(row[3], focus, query_terms, not reader.multi_page)) for row, focus in result]


def complete_focus(body, focus, terms, compact):
    """Keep a short linked fact with its subject without extending into a paragraph."""
    if not focus or len(focus) > 255 or re.search(r"[.!?]\s+[A-Z]", focus):
        return focus
    start = body.find(focus)
    if start < 0:
        return focus
    end = start + len(focus)
    before = re.split(r"(?<=[.!?])\s+", body[:start].rstrip())[-1]
    after = re.split(r"(?<=[.!?])\s+", body[end:].lstrip(), maxsplit=1)[0]
    candidates = []
    for left, right, other in ((before, focus, before), (focus, after, after)):
        pair = left + " " + right
        if not other or len(pair) > 300 or pair not in body or not left.endswith("."):
            continue
        if (
            not right.endswith((".", "?", "!"))
            or other.endswith(" .")
            or re.search(r"https?://|arXiv preprint|Proceedings of", other)
        ):
            continue
        shared = words(other) & words(focus)
        gain = (words(other) - words(focus)) & terms
        abbreviation = re.search(r"\b(?:Dr|Mr|Mrs|Prof|St|Jr|Sr|[A-Z])\.$", left)
        if abbreviation or (
            compact
            and (
                gain
                or shared
                or re.match(
                    r"^(?:He|She|They|It|His|Her|Its|Their|This|These|The (?:film|song|book|series|company|team))\b",
                    right,
                )
            )
        ):
            candidates.append((len(gain), len(shared), -len(pair), pair))
    return max(candidates)[-1] if candidates else focus
