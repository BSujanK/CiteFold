"""Paired pre/post evidence tests. No provider calls or reference hints at retrieval time."""

import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from audit_retrieval import names, norm, out, pages, run

# Independent query-side substitutions. These are topic prompts, not human grades.
rewrites = dict(
    pair.split("=")
    for pair in """
memory=retention agents=assistants information=knowledge context=background
results=findings performance=effectiveness retrieval=lookup model=system
models=systems tasks=assignments response=reply evaluation=assessment
training=learning examples=illustrations method=procedure dataset=collection
observations=perceptions reasoning=inference answers=replies language=linguistic
experience=practice interactions=exchanges instructions=directions
experiments=trials question=inquiry different=distinct benchmark=test
conversation=dialogue generate=produce users=people accuracy=correctness
approach=strategy process=procedure previous=earlier research=study
documents=texts multiple=several human=person knowledge=understanding
""".split()
)


def generate():
    rng = random.Random(188037)  # noqa: S311
    pool = {}
    used = set()
    for k, book in pages.items():
        items = []
        for n, page in enumerate(book, 1):
            for line in re.split(r"(?<=[.!?])\s+", page.replace("\x02", "")):
                if (
                    not 90 <= len(line) <= 300
                    or not line.endswith(".")
                    or re.search(r"arxiv|https|et al\.|proceedings|doi:|preprint|[0-9]{4},", line, re.I)
                ):
                    continue
                tokens = list(dict.fromkeys(re.findall(r"\b[a-z]{5,}\b", line.lower())))
                terms = [w for w in tokens if w in rewrites]
                others = [
                    w
                    for w in tokens
                    if w not in rewrites
                    and w
                    not in "their these which where those other based using there first while table figure".split()
                ]
                if not terms or len(others) < 2:
                    continue
                cues = [*rng.sample(others, 2), rewrites[rng.choice(terms)]]
                rng.shuffle(cues)
                topic = ", ".join(cues)
                if topic in used:
                    continue
                used.add(topic)
                items.append((topic, n, line))
        rng.shuffle(items)
        assert len(items) >= 40, (k, len(items))
        pool[k] = items
    for k, items in pool.items():
        for i, (topic, n, line) in enumerate(items[:40]):
            yield "reworded", f"What does {names[k]} report about {topic}?", [(k, line)]
            for group, key in [("two_aspects", k), ("comparison", rng.choice([a for a in pool if a != k]))]:
                second, _, target = next(x for x in pool[key][i + 1 :] + pool[key][:i] if key != k or x[1] != n)
                q = f"Compare the findings in {names[k]} on {topic} with those in {names[key]} on {second}."
                yield group, q, [(k, line), (key, target)]


if __name__ == "__main__":
    cases = list(generate())
    assert len({q for _, q, _ in cases}) == 3000
    results = Counter()
    with ProcessPoolExecutor(4) as workers, (out / f"research-{sys.argv[1]}.jsonl").open("w", encoding="utf8") as f:
        for i, (case, (hits, ms)) in enumerate(zip(cases, workers.map(run, cases, chunksize=12), strict=True)):
            group, q, refs = case
            ranks = [
                next((j for j, (key, _, s) in enumerate(hits, 1) if key == k and norm(t) in norm(s)), 0)
                for k, t in refs
            ]
            results[group, "all"] += int(all(ranks))
            results[group, "any"] += int(any(ranks))
            f.write(json.dumps([case, ranks, [h[:2] for h in hits], ms]) + "\n")
            if i % 500 == 0:
                print(i, flush=True)
    print(results)
