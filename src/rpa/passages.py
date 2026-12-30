"""Pure-Python query parsing and source-preserving passage boundaries for both readers."""

import re
from collections.abc import Iterable
from functools import lru_cache

QUOTES = re.compile(r'["“]([^"”\n]{2,500})["”]')
ID = re.compile(r"(?<!\d)\d{4}\.\d{4,5}(?!\d)")
BREAK = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9])")
STOP = frozenset(
    """the which what when where why how this that for all each from does did can any between these
are was were and with use used using their its who will compare comparison versus tell papers paper explain show give
about differ different difference differences mention mentions describe discuss find says say provide please summarize
summarise according report reported make into than has have both following research authors there""".split()
)


@lru_cache(maxsize=256)
def alias(name: str) -> re.Pattern[str]:
    parts = re.findall(r"[a-zA-Z]+|\d+", "".join(name.split('"')))
    if ID.fullmatch(name):
        return re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)")
    return re.compile(r"(?<!\w)" + r"[\W_]*".join(map(re.escape, parts)) + r"(?!\w)", re.I)


def parse_query(q: str, catalog: Iterable[tuple[str, str, str]]) -> tuple[list[str], str, list[str]]:
    catalog = list(catalog)
    for key, _, title in catalog:
        if '"' in title and title in q:
            q = q.replace(title, key)
    phrases = QUOTES.findall(q)
    remaining = QUOTES.sub(" ", q)
    # In a topical list a method name can be a keyword inside another paper.
    lists = [
        m.span()
        for m in re.finditer(r"\b\w+(?:,\s*\w+){2,}\b", remaining)
        if re.search(
            r"\b(?:for|regarding|explain|about|relate to|connect|discuss|on|with)\s*$", remaining[: m.start()], re.I
        )
    ]
    choices = []
    for key, short, title in catalog:
        prefix = title.partition(":")[0]
        acronym = "".join(word[0] for word in re.findall("[a-zA-Z]+", prefix))
        expanded = prefix if len(short) >= 3 and short.lower() == acronym.lower() else ""
        for label in dict.fromkeys((title, short, key, expanded)):
            if len(label.strip()) < 2:
                continue
            for match in alias(label).finditer(remaining):
                if not any(left <= match.start() and match.end() <= right for left, right in lists):
                    choices.append((match.start(), match.end(), key))
    spans: list[tuple[int, int, str]] = []
    for a, b, key in sorted(choices, key=lambda x: x[0] - x[1]):
        if not any(a < right and b > left for left, right, _ in spans):
            spans.append((a, b, key))
    # An evaluation dataset can share its name with an indexed paper.
    # Preserve it as a search term when other papers are explicitly named.
    if len({item[2] for item in spans}) > 1 and not phrases:
        subjects = [
            (a, b, k)
            for a, b, k in spans
            if not re.search(
                r"\b(?:results?|evaluat(?:ed|ion|ing)|tested|scores?|performance|accuracy|metrics?)\s+(?:on|using|against)\s+(?:the\s+)?$",
                remaining[:a],
                re.I,
            )
        ]
        if subjects:
            spans = subjects
    for a, b, _ in sorted(spans, reverse=True):
        remaining = remaining[:a] + " " + remaining[b:]
    return list(dict.fromkeys(k for _, _, k in sorted(spans))), remaining, phrases


def literal(phrase: str) -> re.Pattern[str]:
    # Line wraps may vary, but never change decimals or signs.
    parts = re.split(r"\s+", phrase.strip())
    pattern = r"\s+".join(r"\S{1,90}" if re.fullmatch("_+", p) else re.escape(p) for p in parts)
    return re.compile(
        (r"(?<!\w)" if phrase[0].isalnum() else "") + pattern + (r"(?!\w)" if phrase[-1].isalnum() else ""), re.I
    )


def excerpt(text: str, a: int, b: int) -> str:
    """Return a contiguous window, including nearby context for tables and short sentences."""
    left = max(0, a - 310)
    right = min(len(text), b + 310)
    starts = [m.end() for m in BREAK.finditer(text, left, a)]
    ends = [m.start() for m in BREAK.finditer(text, b, right)]
    lo = next((x for x in reversed(starts) if x <= a - 95), 0 if left == 0 else text.find(" ", left, a))
    hi = next((x for x in ends if x >= b + 95), len(text) if right == len(text) else text.rfind(" ", b, right))
    return text[lo if 0 <= lo <= a else left : hi if hi >= b else right].strip()


def aspects(question: str, catalog: list[tuple[str, str, str]]) -> list[tuple[list[str], str]]:
    """Split independent topics without assigning a shared predicate to just the last paper."""
    keys, rest, phrases = parse_query(question, catalog)
    if phrases:
        return [(keys, rest)]
    # A shared list of dimensions applies to every subject. Only split explicit
    # lists after the subjects so method names and coordinated verbs stay intact.
    if len(keys) > 1:
        shared = re.search(r"\b(?:on|in terms of|with respect to|across|regarding)\s+(.+)", question, re.I)
        if shared and not parse_query(shared[1], catalog)[0] and not re.search(r"[?;]\s+\w", shared[1]):
            items = re.split(r",\s*(?:and\s+)?|\s+and\s+", shared[1].rstrip("?. "), flags=re.I)
            if 2 <= len(items) <= 4 and all(
                0 < len(item.split()) <= 6 and set(re.findall(r"[a-z0-9]+", item.lower())) - STOP for item in items
            ):
                return [(keys, item.strip()) for item in items]
    pieces = re.split(
        r"\s*(?:;|\?\s+|\.\s+(?=(?:how|what|when|where|why|which|compare|explain)\b)|"
        r"\bwhereas\b|\bversus\b|\bvs\.?\s+|\bcompared (?:with|to)\b|"
        r"\b(?:and|with|but)\s+(?=(?:those |that )?(?:in |from |how |what |why |which |where |when )))",
        question,
        maxsplit=3,
        flags=re.I,
    )
    parts = []
    for piece in pieces:
        scope, topic, _ = parse_query(piece, catalog)
        if not set(re.findall(r"[a-z0-9]{3,}", topic.lower())) - STOP:
            return [(keys, rest)]
        parts.append((scope or keys, topic))
    # A trailing "compared with the original X" names the other subject but
    # supplies no independent predicate. Apply the same topic to both.
    if len(keys) > 1 and any(
        not set(re.findall(r"[a-z]{3,}", topic.lower()))
        - STOP
        - {"original", "new", "earlier", "older", "version", "previous", "other", "first", "second"}
        for _, topic in parts
    ):
        return [(keys, rest)]
    return parts
