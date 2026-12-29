"""Install the optional Apache-2.0 TinyBERT pair scorer in the hosted reader."""

import hashlib
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2/resolve/81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc/"
FILES = {
    "rerank.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    "rerank.onnx": ("onnx/model_quint8_avx2.onnx", "a1ebdfe09dc81382cfabe64ddce946c1e75c9afaef0ec4e8d4f6d8274b23b48c"),
}


def install(target):
    target.mkdir(exist_ok=True, parents=True)
    for name, (source, digest) in FILES.items():
        dest = target / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        with urllib.request.urlopen(REPO + source, timeout=90) as response:  # noqa: S310 - pinned HTTPS and digest
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}")
        dest.write_bytes(payload)


if __name__ == "__main__":
    install(Path("data/citefold/data"))
