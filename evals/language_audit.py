"""Inspect natural questions through the streamed no-key API and a fixed ten-result cutoff."""

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
from audit_retrieval import build, load, names, norm, out, pages, search

from api.index import app, ranker  # isort: skip
from fastapi.testclient import TestClient
from passages import parse_query


def measure(question, refs, hits):
    keys = parse_query(question, ranker.catalog)[0]
    ranks = []
    failures = []
    for key, target in refs:
        wanted = norm(target)
        expected = [i for i, page in enumerate(pages[key], 1) if wanted in norm(page)]
        assert expected
        r = next((i for i, (k, n, t) in enumerate(hits, 1) if k == key and n in expected and wanted in norm(t)), 0)
        ranks.append(r)
        if r:
            continue
        if keys and key not in keys:
            reason = "paper scope"
        elif not any(k == key for k, _, _ in hits):
            reason = "paper missing"
        elif not any(k == key and n in expected for k, n, _ in hits):
            reason = "page missing"
        else:
            reason = "excerpt misses target"
        failures.append(f"{names[key]} p. {expected} | {reason} | {target}")
    return ranks, failures


def triples(hits):
    rows = [(h["paper_id"], h["page"], h["quote"]) for h in hits]
    assert all(norm(s) in norm(pages[k][n - 1]) and len(s) <= 2000 for k, n, s in rows)
    return rows


def main():
    if not (out / "cases.json").exists():
        build()
    live = "--live" in sys.argv
    cases = [x for x in load("cases.json") if x[0] in ("plain", "comparison")]
    variants = Path("evals/reworded.txt").read_text("utf8").splitlines()
    assert len(cases) == len(set(variants)) == 46
    stats = Counter()
    results = []
    with httpx.Client(base_url="https://citefold.vercel.app", timeout=45) if live else TestClient(app) as client:
        assert client.get("/readyz").json()["dense"]
        for (kind, q, refs), variant in zip(cases, variants, strict=True):
            for style, text in [("original", q), ("reworded", variant)]:
                if live:
                    time.sleep(0.5)
                ranked = triples(search(text, 10))
                r, fail = measure(text, refs, ranked)
                reply = client.post("/v1/ask/stream", headers={"X-Citefold-Provider": "local"}, json={"question": text})
                reply.raise_for_status()
                data = json.loads(reply.text.split("event: result\ndata: ")[1])
                shown = triples(data["answer"]["citations"])
                auto, miss = measure(text, refs, shown)
                prefix = (kind, style)
                stats[*prefix, "top10"] += all(r)
                stats[*prefix, "auto"] += all(auto)
                results.append(
                    [
                        kind,
                        style,
                        text,
                        data["mode"],
                        len(shown),
                        r,
                        auto,
                        "\n".join(fail),
                        "\n".join(miss),
                        [(names[k], n) for k, n, _ in shown],
                    ]
                )
    with (out / ("language-live.csv" if live else "language-review.csv")).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Suite",
                "Style",
                "Question",
                "Mode",
                "Shown",
                "Ranks at ten",
                "Auto ranks",
                "Miss at ten",
                "Auto miss",
                "Auto pages",
            ]
        )
        w.writerows(results)
    print(stats)


if __name__ == "__main__":
    main()
