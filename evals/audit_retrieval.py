"""Offline CiteFold retrieval audit. Run from repository root after staging the hosted corpus."""

import collections
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pypdfium2 as pdf
import yaml

base = Path("data/citefold")
out = Path("data/retrieval-audit")
out.mkdir(exist_ok=True)
os.environ.pop("BLOB_READ_WRITE_TOKEN", None)
sys.path.insert(0, str(base.resolve()))
from api.index import pages, papers, search  # noqa: E402

names = {p["paper_id"]: p["short"] for p in papers}


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


def dump(name, data):
    (out / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


def load(name):
    return json.loads((out / name).read_text(encoding="utf8"))


def build():
    rng = random.Random(20261227)  # noqa: S311 - reproducible sampling
    cases = []
    corpus = {}
    stop = set(
        """the and for from are has had have was were not can this that their these those with which using
our into each across more than such one its all both only also through when what how why where
without other will between been they about after based may use used two but any who per first
second does some over while well then before like most same different these them there his her
you your arxiv https org proceedings pages conference doi table figure appendix results show
shows shown introduction al preprint et number section model models large language agent agents
system systems memory data task tasks using performance method methods information learning
previous""".split()
    )
    for k, title in names.items():
        with pdf.PdfDocument(base / "data" / (k + ".pdf")) as doc:
            texts = [re.sub(r"\s+", " ", doc[i].get_textpage().get_text_bounded()) for i in range(len(doc))]
        assert texts == pages[k], k
        corpus[k] = list(map(norm, texts))
        candidates = collections.defaultdict(set)
        masks = {}
        for n, t in enumerate(texts, 1):
            t = t.replace("\x02", "")
            for m in re.finditer(r"\b([A-Za-z]{4,}) ([a-zA-Z]{4,})\b", t):
                a, b = m.group().lower().split()
                if a not in stop and b not in stop and a != b:
                    candidates[a + " " + b].add(n)
            for line in re.split(r"(?<=[.!?])\s+", t):
                if not 55 <= len(line) <= 450 or re.search(
                    r"https|arXiv|\bdoi\b|et al\.|\d{4}[a-z]?\b,|Proceedings", line, re.I
                ):
                    continue
                words = line.split()
                choices = [
                    i
                    for i in range(4, len(words) - 4)
                    if re.fullmatch(r"[A-Za-z]{6,}|[A-Z]{2,}|[0-9]+[.%0-9]*", words[i])
                    and words[i].lower() not in stop
                    and words[i].lower() not in title.lower()
                ]
                if not choices:
                    continue
                i = rng.choice(choices)
                fragment = words[i - 4 : i + 5]
                answer = " ".join(fragment)
                fragment[4] = "___"
                masks[" ".join(fragment)] = (n, answer)
        # Prefer terms that occur on multiple pages. Keep a separate single-page stratum.
        multi = [a for a, v in candidates.items() if len(v) > 1]
        single = [a for a, v in candidates.items() if len(v) == 1]
        rng.shuffle(multi)
        rng.shuffle(single)
        terms = multi[:30] + single[: 50 - min(30, len(multi))]
        assert len(terms) == 50 and len(masks) >= 50, (title, len(terms), len(masks))
        for term in terms:
            cases.append(["phrase", f'Where does {title} mention "{term}"?', [[k, term]]])
        for fragment in rng.sample(sorted(masks), 50):
            cases.append(["masked", f'In {title}, what completes "{fragment}"?', [[k, masks[fragment][1]]]])
    for t in yaml.safe_load(Path("evals/retrieval_dev.yaml").read_text(encoding="utf8"))["targets"]:
        for style in ("keywords", "plain"):
            cases.append([style, t[style], [[t["paper"], t["text"]]]])
    for item in yaml.safe_load(Path("evals/questions.yaml").read_text(encoding="utf8"))["questions"]:
        cases.append([item["type"], item["question"], [[e["paper"], e["quote"]] for e in item["evidence"]]])
    assert len(set(c[1] for c in cases)) == len(cases)
    dump("cases.json", cases)
    dump("corpus.json", corpus)
    print(
        len(cases), sum(map(len, corpus.values())), hashlib.sha256((base / "data/search.json").read_bytes()).hexdigest()
    )


def run(case):
    t = time.perf_counter()
    hits = search(case[1], 10)
    return [[h["paper_id"], h["page"], h["quote"]] for h in hits], round((time.perf_counter() - t) * 1000, 2)


def hosted():
    assert (base / "api/index.py").read_text() == Path("deploy/vercel/index.py").read_text()
    with ProcessPoolExecutor(5) as pool:
        results = []
        for i, row in enumerate(pool.map(run, load("cases.json"), chunksize=10)):
            results.append(row)
            if i % 500 == 0:
                print(i, flush=True)
        dump("hosted.json", results)


if __name__ == "__main__":
    build()
    hosted()
