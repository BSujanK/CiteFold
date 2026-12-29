"""Offline retrieval only. No answers, supporting facts or generated rewrites enter the index."""

import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

base = Path(os.getenv("READER_STAGE", "data/citefold"))
root = Path("data/independent")
pair_dir = base / "models" if (base / "models").exists() else base / "data"
sys.path.insert(0, str(base))
from dense import Dense  # noqa: E402
from ranking import Ranker  # noqa: E402


def init():
    global encoder, vector_dir
    digest = hashlib.sha256()
    for file in ["data/encoder.onnx", "data/tokenizer.json", "dense.py"]:
        digest.update((base / file).read_bytes())
    vector_dir = root / "vectors" / digest.hexdigest()
    vector_dir.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    from tokenizers import Tokenizer

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    encoder = Dense.__new__(Dense)
    encoder.session = ort.InferenceSession(
        str(base / "data/encoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    encoder.tokenizer = Tokenizer.from_file(str(base / "data/tokenizer.json"))


def prepare(docs):
    # Cache only source embeddings. Invalidate on any model, source or encoder change.
    signature = hashlib.sha256(json.dumps(docs).encode()).hexdigest()
    cache = vector_dir / (signature + ".npy")
    vectors = []
    encoder.locations = []
    if "--follow" in sys.argv:
        deadline = time.monotonic() + 600
        while not cache.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Missing vectors. Check cache run and resume.")
            time.sleep(2)
    saved = cache.exists()
    for k, _, pages, titles in docs:
        for n, (page, heading) in enumerate(zip(pages, titles, strict=True), 1):
            for start in range(0, len(page), 1250):
                part = page[start : start + 1250]
                if not saved:
                    vectors.append(encoder.query(part))
                encoder.locations.append((k, n, start + len(part) // 2, heading))
    if not saved:
        temporary = cache.with_suffix(f".{os.getpid()}.part.npy")
        np.save(temporary, np.stack(vectors))
        temporary.replace(cache)
    encoder.vec = np.load(cache, allow_pickle=False)
    assert encoder.vec.shape == (len(encoder.locations), 384)


def run(item):
    i, line = item
    docs, qs = json.loads(line)
    prepare(docs)
    if "--cache" in sys.argv:
        return i, []
    catalog = [dict(paper_id=k, title=t, short=t, pages=len(p)) for k, t, p, _ in docs]
    books = {k: p for k, _, p, _ in docs}
    ranker = Ranker(root, catalog, books)
    ranker.root = pair_dir
    ranker.dense = encoder
    results = []
    for uid, q, category, alts in qs:
        limit = 12 if len(q) > 100 or re.search("compare|differ|versus", q, re.I) else 10
        ranked = ranker.find(q)
        if "--contextual" in sys.argv:
            from contextual import select

            chosen = select(ranker, q, ranked, limit)
            ranked = [row for row, _ in chosen]
            focus = [sentence for _, sentence in chosen]
            assert all(not line or line in row[3] for row, line in chosen)
        else:
            ranked = ranked[:limit]
        primary = [dict(paper_id=m["paper_id"], page=n, quote=s) for _, m, n, s in ranked]
        hits = ranked + ranker.other_matches(q, primary)
        spans = []
        for _, meta, n, text in hits:
            key = meta["paper_id"]
            assert text and text in books[key][n - 1]
            spans.append((key, n, books[key][n - 1].index(text), len(text)))
        ranks = []
        for refs in alts:
            ranks.append(
                [
                    next(
                        (
                            j
                            for j, (_, meta, n, s) in enumerate(hits, 1)
                            if meta["paper_id"] == k and n in pages and text in s
                        ),
                        0,
                    )
                    for k, pages, text in refs
                ]
            )
        results.append([uid, category, len(primary), ranks, spans])
        if "--contextual" in sys.argv:
            results[-1].append(focus)
    return i, results


if __name__ == "__main__":
    path = root / ("cache-progress.jsonl" if "--cache" in sys.argv else os.getenv("RUN_FILE", "runs.jsonl"))
    if "--cache" not in sys.argv:
        paths = ["ranking.py", "passages.py", "dense.py", "data/encoder.onnx", "data/tokenizer.json"]
        if "--contextual" in sys.argv:
            if not os.getenv("RUN_FILE"):
                raise ValueError("Use a separate RUN_FILE for contextual results")
            paths.append("contextual.py")
        paths.extend(f"{pair_dir.name}/{name}" for name in ("rerank.onnx", "rerank.json") if (pair_dir / name).exists())
        hashes = {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in paths}
        hashes["cases"] = hashlib.sha256((root / "cases.jsonl").read_bytes()).hexdigest()
        manifest = path.with_suffix(".manifest.json")
        if path.exists() and (not manifest.exists() or json.loads(manifest.read_bytes()) != hashes):
            raise ValueError("Use a fresh RUN_FILE for a new reader or input.")
        manifest.write_text(json.dumps(hashes, indent=2))
    done = {json.loads(x)[0] for x in path.read_bytes().splitlines()} if path.exists() else set()
    lines = (root / "cases.jsonl").read_bytes().splitlines()
    start = time.time()
    with (
        ProcessPoolExecutor(int(os.getenv("WORKERS", "6")), initializer=init) as pool,
        path.open("a", encoding="utf8") as f,
    ):
        for count, row in enumerate(
            pool.map(run, ((i, s) for i, s in enumerate(lines) if i not in done), chunksize=2), 1
        ):
            print(json.dumps(row), file=f, flush=True)
            if count % 50 == 0 or count == 1:
                print(len(done) + count, len(lines), round(time.time() - start), flush=True)
