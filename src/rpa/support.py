"""Deterministic checks for measured values. These do not prove entailment."""

import re
import unicodedata

MARKER = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_VALUE = re.compile(
    r"(?<![\w.+-])([+-]?\d+(?:\.\d+)?)(?:\s*(%|percent\b|ms\b|seconds?\b|tokens?\b|samples?\b|participants?\b))?(?!\w|\.\d)",
    re.I,
)


def measurements(text: str) -> set[str]:
    clean = unicodedata.normalize("NFKC", text).lower().replace("−", "-")
    clean = re.sub(r"(?<=\d),(?=\d{3}\b)", "", clean)
    values = set()
    for number, unit in _VALUE.findall(clean):
        # Leave years, list numbers, citation indices and model names alone.
        if not unit and "." not in number:
            continue
        unit = "%" if unit == "percent" else unit
        if unit.endswith("s") and unit != "ms":
            unit = unit[:-1]
        values.add(number + unit)
    return values


def unsupported_values(text: str, quotes: dict[int, str]) -> list[str]:
    """Use only the citations attached to each sentence, never the whole retrieval pool."""
    problems = []
    # Some providers put the citation immediately after the sentence terminator.
    text = re.sub(r"([.!?])[ \t]+((?:\[\d{1,3}(?: *, *\d{1,3})*\][ \t]*)+)", lambda m: m[2].strip() + m[1] + " ", text)
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        values = measurements(MARKER.sub("", sentence))
        if not values:
            continue
        refs = {int(n) for group in MARKER.findall(sentence) for n in group.split(",")}
        for n in refs:
            values -= measurements(quotes.get(n, ""))
        if values:
            problems.append("No matching value in the sentence's cited evidence for " + ", ".join(sorted(values)))
    return problems


def misplaced_values(text: str, sources: dict[int, tuple[str, str]]) -> list[str]:
    """Reject a measured value attributed to the other paper in a comparison.

    Only apply to explicit labels and unambiguous attributions. A shared trailing
    citation list cannot justify swapping the two reported values.
    """
    labels = {label for label, _ in sources.values() if len(label) >= 3}
    if len(labels) < 2:
        return []
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(labels, key=len, reverse=True))) + r")(?!\w)", re.I
    )
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        names = list(pattern.finditer(sentence))
        if not names:
            continue
        refs = {int(n) for group in MARKER.findall(sentence) for n in group.split(",")}
        for index, name in enumerate(names):
            end = names[index + 1].start() if index + 1 < len(names) else len(sentence)
            part = sentence[name.end() : end]
            values = measurements(MARKER.sub("", part))
            if not values or (len(names) > 1 and len(values) != 1):
                continue
            label = name.group()
            own: set[str] = set()
            other: set[str] = set()
            for n in refs:
                if n in sources:
                    paper, quote = sources[n]
                    (own if paper.casefold() == label.casefold() else other).update(measurements(quote))
            if (values - own) & other:
                return [f"Check which measurement belongs to {label}. Cite its own result separately."]
    return []
