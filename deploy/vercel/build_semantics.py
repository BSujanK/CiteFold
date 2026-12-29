"""Compile BGE nearest-passage postings offline for the hosted reader."""

import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

root = Path("data/citefold/data")
raw = (root / "search.json").read_bytes()
_, pages = json.loads(raw)
documents = []
locations = []
counts = Counter()
for key, book in pages.items():
    for n, original in enumerate(book, 1):
        text = original.replace("\x02", "")
        counts.update(re.findall(r"\b[a-z]{3,}\b", text.lower()))
        for start in range(0, len(text), 480):
            part = text[start : start + 750]
            if len(part) > 60:
                documents.append(part)
                locations.append([key, n, start + len(part) // 2])
vocab = sorted(w for w, c in counts.items() if c >= 3)
model = TextEmbedding("BAAI/bge-small-en-v1.5", threads=4, cache_dir="data/models", local_files_only=True)
print(len(documents), len(vocab), flush=True)


def encode(items):
    vectors = []
    for i, vector in enumerate(model.passage_embed(items, batch_size=24)):
        if i % 1000 == 0:
            print(i, flush=True)
        vectors.append(vector)
    return np.array(vectors, dtype=np.float32)


dense = encode(documents)
words = encode(vocab)
postings = {}
for offset in range(0, len(vocab), 128):
    sims = words[offset : offset + 128] @ dense.T
    for word, scores in zip(vocab[offset : offset + 128], sims, strict=True):
        ids = np.argpartition(-scores, 48)[:48]
        postings[word] = [int(x) for x in ids[np.argsort(-scores[ids])]]
payload = dict(sha256=hashlib.sha256(raw).hexdigest(), locations=locations, postings=postings)
(root / "semantic.json.gz").write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":")).encode(), mtime=0))
print("Semantic postings ready")
