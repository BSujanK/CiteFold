"""Export the local BGE index with PDF coordinates. Only the staged papers are eligible."""

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from rpa.config import Settings
from rpa.embed import FastEmbedder
from rpa.index import PaperIndex

root = Path("data/citefold/data")
raw = (root / "search.json").read_bytes()
_, books = json.loads(raw)
model = "BAAI/bge-small-en-v1.5"
assert Settings(_env_file=None).embed_model == model
embedder = FastEmbedder(model, Path("data/models"))
locations = []
vectors = []
with tempfile.TemporaryDirectory() as folder:
    source = Path("data/qdrant")
    target = Path(folder)
    shutil.copy(source / "meta.json", target)
    for file in source.glob("collection/*/storage.sqlite"):
        dest = target / file.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)
        copy = sqlite3.connect(dest)
        db.backup(copy)
        db.close()
        copy.close()
    client = QdrantClient(path=folder)
    index = PaperIndex(client, embedder)
    try:
        cursor = None
        while True:
            points, cursor = client.scroll(index.collection, limit=200, offset=cursor, with_vectors=["dense"])
            for pt in points:
                payload = pt.payload
                k, n = payload["paper_id"], payload["page"]
                if k not in books or not 1 <= n <= len(books[k]):
                    continue
                # Locate a long shared token sequence near the chunk centre.
                text = books[k][n - 1].replace("\x02", "")
                matches = list(re.finditer(r"\w+", text.lower()))
                tokens = [m.group() for m in matches]
                chunk = re.findall(r"\w+", payload["text"].lower())
                offsets = {tuple(tokens[i : i + 5]): matches[i].start() for i in range(len(tokens) - 4)}
                shared = [offsets[t] for i in range(len(chunk) - 4) if (t := tuple(chunk[i : i + 5])) in offsets]
                if not shared:
                    continue
                locations.append((k, n, shared[len(shared) // 2], payload["section"]))
                vectors.append(pt.vector["dense"])
            if cursor is None:
                break
    finally:
        client.close()
assert {row[0] for row in locations} == set(books)
base = next(
    Path("data/models/models--Qdrant--bge-small-en-v1.5-onnx-Q/snapshots").glob("*/model_optimized.onnx")
).parent
np.save(root / "chunks.npy", np.asarray(vectors, dtype=np.float32))
(root / "chunks.json").write_text(json.dumps([hashlib.sha256(raw).hexdigest(), locations]))
shutil.copy(base / "model_optimized.onnx", root / "encoder.onnx")
shutil.copy(base / "tokenizer.json", root / "tokenizer.json")
print("Mapped", len(vectors), "chunks")
