"""Rescore saved source coordinates, without running the retriever a second time."""

import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path("data/independent")
sys.path.insert(0, "data/citefold")
from passages import parse_query  # noqa: E402


def score():
    payload = (root / "cases.jsonl").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == "2627f35c08a90cfa85b0d4f6b453a778bcb26645944e09057a3e42b604730479"
    output = root / os.environ.get("REPORT_DIR", "")
    output.mkdir(exist_ok=True)
    lines = payload.splitlines()
    rows = []
    stats = defaultdict(Counter)
    seen = set()
    live = json.loads(Path("data/citefold/data/search.json").read_bytes())[0]
    keys = {p["paper_id"] for p in live}
    labels = {p["title"].strip().casefold() for p in live}
    for line in (root / os.getenv("RUN_FILE", "runs.jsonl")).read_bytes().splitlines():
        i, results = json.loads(line)
        docs, qs = json.loads(lines[i])
        book = {key: pages for key, title, pages, _ in docs}
        source = "HotpotQA" if len(docs) > 1 else "QASPER"
        for (uid, q, kind, alts), (run_id, category, n, ranks, spans, *_) in zip(qs, results, strict=True):
            assert uid == run_id and category == kind
            assert uid not in seen
            seen.add(uid)
            hits = [(key, page, book[key][page - 1][start : start + length]) for key, page, start, length in spans]
            actual = [
                [
                    next((j for j, (doc, p, s) in enumerate(hits, 1) if doc == k and p in pages and evidence in s), 0)
                    for k, pages, evidence in refs
                ]
                for refs in alts
            ]
            assert actual == ranks

            def complete(limit, actual=actual):
                return any(all(0 < r <= limit for r in rs) for rs in actual)

            any_hit = any(0 < r <= n for rs in actual for r in rs)
            primary = complete(n)
            expanded = complete(len(hits))
            reached = any(
                all(any(key == k and page in pp for key, page, _ in hits[:n]) for k, pp, _ in refs) for refs in alts
            )
            in_live = any(all(k in keys or k.strip().casefold() in labels for k, _, _ in refs) for refs in alts)
            expected = [{key for key, _, _ in refs} for refs in alts]
            scope = set(parse_query(q, [(key, title, title) for key, title, _, _ in docs])[0])
            blocked = bool(scope and not any(req <= scope for req in expected))
            retrieved = {key for key, _, _ in hits[:n]}
            doc_hit = any(req <= retrieved for req in expected)
            exhaustive = len(retrieved) == len(book)
            if primary:
                reason = "Complete"
            elif not n:
                reason = "Empty result"
            elif not doc_hit:
                reason = "Missing source"
            elif not reached:
                reason = "Missing passage unit"
            else:
                reason = "Incomplete excerpt"
            for bucket in ["all", source, source + "-" + kind]:
                stats[bucket].update(
                    total=1,
                    documents=int(doc_hit),
                    scope_excludes_evidence=int(blocked),
                    scope_excludes_failed=int(blocked and not primary),
                    exhaustive=int(exhaustive),
                    complete_exhaustive=int(primary and exhaustive),
                    complete_first=int(complete(min(n, 1))),
                    top3=int(complete(min(n, 3))),
                    top5=int(complete(min(n, 5))),
                    complete=int(primary),
                    expanded=int(expanded),
                    any_hit=int(any_hit),
                    units=int(reached),
                    indexed=int(in_live),
                    no_results=int(n == 0),
                    hits=n,
                )
            text = q if not q.lstrip().startswith(("=", "+", "-", "@")) else "'" + q
            rows.append(
                [
                    source,
                    kind,
                    uid,
                    text,
                    n,
                    primary,
                    expanded,
                    any_hit,
                    reached,
                    json.dumps(actual),
                    json.dumps([[k for k, _, _ in refs] for refs in alts]),
                    json.dumps(spans),
                    reason,
                    blocked,
                    json.dumps(
                        [[{"source": k, "unit": pp, "text": s} for k, pp, s in refs] for refs in alts],
                        ensure_ascii=False,
                    ),
                    json.dumps([{"source": k, "unit": pp, "text": s} for k, pp, s in hits], ensure_ascii=False),
                ]
            )
    print(len(seen), dict(stats["all"]))
    if len(seen) != 10000:
        return
    assert len(rows) == 10000
    with (output / "external-results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Dataset",
                "Subset",
                "ID",
                "Question",
                "Primary count",
                "Complete",
                "Complete incl extra",
                "Any evidence",
                "All source units",
                "Evidence ranks by annotation (0 missing)",
                "Required sources",
                "Returned source, unit, start, length",
                "Primary outcome",
                "Initial title parser excludes required source",
                "Human evidence sets",
                "Retrieved excerpts",
            ]
        )
        w.writerows(rows)
    (output / "summary.json").write_text(json.dumps(stats, indent=2))
    for k, v in stats.items():
        print(k, v["complete"], v["total"], round(100 * v["complete"] / v["total"], 2))


if __name__ == "__main__":
    score()
