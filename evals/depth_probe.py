"""Paired full-sentence retrieval audit at production Auto limits."""

import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from audit_retrieval import base, names, norm, out, pages, pdf, search
from research_probe import rewrites


def build():
    rng = random.Random(402681)  # noqa: S311
    books = {}
    prior = {
        t for row in (out / "research-after.jsonl").read_text("utf8").splitlines() for _, t in json.loads(row)[0][2]
    }
    for k, book in pages.items():
        buckets = []
        with pdf.PdfDocument(base / "data" / (k + ".pdf")) as doc:
            for i, page in enumerate(book):
                assert re.sub(r"\s+", " ", doc[i].get_textpage().get_text_bounded()) == page
                bucket = []
                for sentence in re.split(r"(?<=[.!?])\s+", page.replace("\x02", "")):
                    if not 80 <= len(sentence) <= 360 or sentence in prior or not sentence.endswith("."):
                        continue
                    if re.search(r"http|et al\.|proceedings|doi:|preprint|arxiv|[0-9]{4},", sentence, re.I):
                        continue
                    words = list(dict.fromkeys(re.findall(r"\b[a-z]{5,}\b", sentence.lower())))
                    cues = [
                        w
                        for w in words
                        if w
                        not in "their these which where those other based using there first while table figure".split()
                    ]
                    if len(cues) < 5:
                        continue
                    rng.shuffle(cues)
                    bucket.append((k, i + 1, sentence, cues))
                rng.shuffle(bucket)
                buckets.append(bucket)
        rows = []
        while any(buckets):
            rng.shuffle(buckets)
            rows.extend(b.pop() for b in buckets if b)
        seen = set()
        chosen = []
        for item in rows:
            body = item[2].split()
            cut = len(body) // 3
            signature = (" ".join(body[:cut]), " ".join(body[-cut:]))
            topic_id = tuple(rewrites.get(w, w) for w in item[3][:4])
            if signature in seen or topic_id in seen:
                continue
            seen.update([signature, topic_id])
            chosen.append(item)
        rows = chosen
        assert len(rows) >= 80, (k, len(rows))
        books[k] = rows

    def topic(item):
        return ", ".join(rewrites.get(w, w) for w in item[3][:4])

    def ref(item):
        return item[:3]

    keys = list(books)
    cases = []
    for j, k in enumerate(keys):
        rows = books[k]
        for i in range(40):
            a = rows[i]
            b = next(x for x in rows[i + 40 :] + rows if x[1] != a[1])
            c = books[keys[(j + i % 24 + 1) % 25]][40 + i]
            d = books[keys[(j + (i + 11) % 24 + 1) % 25]][i]
            label = names[k]
            body = a[2].split()
            cut = len(body) // 3
            prompts = [
                ("topic", f"How does {label} connect {topic(a)}?", [a]),
                ("gap", f"In {label}, what is missing between {' '.join(body[:cut])} … {' '.join(body[-cut:])}?", [a]),
                ("two_pages", f"In {label}, explain {topic(a)}. How does this relate to {topic(b)}?", [a, b]),
                ("pair", f"Contrast {label} regarding {topic(b)} versus {names[c[0]]} regarding {topic(c)}.", [b, c]),
                (
                    "three",
                    f"Summarize the evidence from {label} for {topic(a)}; "
                    f"{names[c[0]]} for {topic(c)}; {names[d[0]]} for {topic(d)}.",
                    [a, c, d],
                ),
            ]
            for kind, q, refs in prompts:
                cases.append([kind, q, [ref(r) for r in refs]])
    assert len({q for _, q, _ in cases}) == 5000
    return cases


def test_case(case):
    kind, q, refs = case
    limit = 12 if len(q) > 100 or re.search("compare|differ|versus", q, re.I) else 8
    hits = search(q, limit)
    found = [(h["paper_id"], h["page"], norm(h["quote"])) for h in hits]
    assert all(t and t in norm(pages[k][n - 1]) for k, n, t in found)
    ranks = [
        next((i for i, (key, page, text) in enumerate(found, 1) if (key, page) == (k, n) and norm(s) in text), 0)
        for k, n, s in refs
    ]
    return kind, limit, ranks, [[k, n] for k, n, _ in found]


if __name__ == "__main__":
    path = out / "depth-questions.json"
    stage = sys.argv[1]
    if stage == "freeze":
        path.write_text(json.dumps(build()), "utf8")
        print(hashlib.sha256(path.read_bytes()).hexdigest())
        sys.exit()
    cases = json.loads(path.read_bytes())
    counts = Counter()
    with ProcessPoolExecutor(4) as pool, (out / f"depth-{stage}.jsonl").open("w") as f:
        for i, row in enumerate(pool.map(test_case, cases, chunksize=10)):
            kind, limit, ranks, _ = row
            counts[kind] += int(all(ranks))
            f.write(json.dumps(row) + "\n")
            if i % 500 == 0:
                print(i, flush=True)
    print(counts)
