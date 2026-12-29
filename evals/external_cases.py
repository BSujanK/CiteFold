"""Freeze original, non-duplicate questions with complete textual evidence before scoring."""

import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

root = Path("data/independent")
sys.path.insert(0, str(root / "deps"))
import pyarrow.parquet as pq  # noqa: E402


def clean(text):
    return " ".join(text.replace("\x02", "").split())


def main():
    seen = set()
    groups = []
    stats = Counter()
    live = json.loads(Path("data/citefold/data/search.json").read_bytes())[0]
    for part in ("test", "dev", "train"):
        with tarfile.open(root / ("test.tgz" if part == "test" else "train.tgz")) as archive:
            papers = json.load(archive.extractfile(f"qasper-{part}-v0.3.json"))
        for pid, doc in papers.items():
            assert pid not in {p["paper_id"] for p in live}
            pages = []
            sections = []
            lookup = defaultdict(list)
            for section, paras in [
                ("Abstract", [doc["abstract"]]),
                *[(s["section_name"] or "", s["paragraphs"]) for s in doc["full_text"]],
                ("Captions", [fig["caption"] for fig in doc["figures_and_tables"]]),
            ]:
                start = len(pages)
                for para in paras:
                    line = clean(para or "")
                    if not line:
                        continue
                    if len(pages) == start or len(pages[-1]) + len(line) > 1300:
                        pages.append(line)
                        sections.append(section)
                    else:
                        pages[-1] += " " + line
                    lookup[line].append(len(pages))
            questions = []
            for qa in doc["qas"]:
                q = qa["question"]
                alternatives = []
                for label in qa["answers"]:
                    ans = label["answer"]
                    refs = [clean(e) for e in ans["evidence"]]
                    if not ans["unanswerable"] and refs and all(e in lookup for e in refs):
                        alternatives.append([[pid, lookup[e], e] for e in dict.fromkeys(refs)])
                if not alternatives:
                    stats["no complete text evidence"] += 1
                elif clean(q).casefold() in seen:
                    stats["duplicate"] += 1
                else:
                    seen.add(clean(q).casefold())
                    questions.append([qa["question_id"], q, part, alternatives])
            if questions:
                groups.append([[[pid, doc["title"], pages, sections]], questions])
    print("Qasper", len(seen), len(groups), stats)
    table = pq.read_table(root / "hot.parquet")
    hot = Counter()
    for row in table.to_pylist():
        if len(seen) == 10000:
            break
        q = row["question"]
        if clean(q).casefold() in seen:
            continue
        ctx = row["context"]
        docs = dict(zip(ctx["title"], ctx["sentences"], strict=True))
        if len(docs) != 10:
            continue
        sf = row["supporting_facts"]
        gold = []
        for title, idx in zip(sf["title"], sf["sent_id"], strict=True):
            if title not in docs or not 0 <= idx < len(docs[title]) or not clean(docs[title][idx]):
                break
            gold.append([title, [1], clean(docs[title][idx])])
        else:
            if gold:
                seen.add(clean(q).casefold())
                hot[row["type"]] += 1
                groups.append(
                    [
                        [[t, t, [clean(t + " . " + " ".join(sentences))], [""]] for t, sentences in docs.items()],
                        [[row["id"], q, row["type"], [gold]]],
                    ]
                )
    assert len(seen) == 10000
    payload = "\n".join(json.dumps(g, ensure_ascii=False) for g in groups).encode()
    print(hot, len(groups), hashlib.sha256(payload).hexdigest())
    (root / "cases.jsonl").write_bytes(payload)


if __name__ == "__main__":
    main()
