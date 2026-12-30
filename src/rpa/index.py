"""The searchable index, in Qdrant."""

import atexit
import hashlib
import re
import warnings
from itertools import zip_longest
from typing import Literal

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .embed import Embedder, bm25_document, bm25_query
from .models import Chunk, ParsedPaper
from .passages import aspects, parse_query
from .structure import STRUCTURE_VERSION

Mode = Literal["dense", "bm25", "hybrid"]


INDEX_DOWN = (ResponseHandlingException, UnexpectedResponse)  # what a missing or failing Qdrant server raises


class IndexNotReady(RuntimeError):
    pass


class PaperIndex:
    """One collection per (embedding model, chunker version), so vectors from two versions never mix."""

    def __init__(self, client: QdrantClient, embedder: Embedder, catalog: list[tuple[str, str, str]] | None = None):
        self.client, self.embedder = client, embedder
        self.catalog = catalog or []
        key = hashlib.sha256(f"{embedder.name}/{STRUCTURE_VERSION}".encode()).hexdigest()[:10]
        self.collection = f"rpa_{key}"

    def create(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the embedded store has no payload indexes and says so every time
            self.client.create_payload_index(self.collection, "paper_id", models.PayloadSchemaType.KEYWORD)

    def add(self, paper: ParsedPaper) -> int:
        """Adds a paper, replacing whatever was stored for it."""
        self.create()
        chunks = [c for c in paper.chunks if c.searchable]
        # The title and section go into the vector: "the accuracy is 92.5%" means little without them.
        texts = [f"{paper.meta.label}\n{c.section}\n{c.text}" for c in chunks]
        points = []
        for chunk, text, dense in zip(chunks, texts, self.embedder.documents(texts), strict=True):
            indices, values = bm25_document(text)
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    payload=chunk.model_dump(),
                    vector={"dense": dense, "bm25": models.SparseVector(indices=indices, values=values)},
                )
            )
        # Never delete the previous paper before its replacement is accepted.
        if points:
            self.client.upsert(self.collection, points, wait=True)
            stale = _only(paper.meta.paper_id)
            stale.must_not = [models.HasIdCondition(has_id=[chunk.chunk_id for chunk in chunks])]
            self.client.delete(self.collection, models.FilterSelector(filter=stale), wait=True)
        else:
            self.remove(paper.meta.paper_id)
        return len(points)

    def remove(self, paper_id: str) -> None:
        self.client.delete(self.collection, models.FilterSelector(filter=_only(paper_id)), wait=True)

    def search(self, query: str, limit: int = 8, mode: Mode = "hybrid") -> list[Chunk]:
        self.require()
        if mode != "hybrid" or not self.catalog:
            return self._lookup(query, limit, mode)
        keys, _, phrases = parse_query(query, self.catalog)
        if phrases:
            if keys:
                return _interleave([self._lookup(query, limit, mode, k) for k in keys[: min(6, limit)]], limit)
            return self._lookup(query, limit, mode)
        groups: list[list[Chunk]] = []
        facets = aspects(query, self.catalog)
        for scope, topic in facets:
            for key in scope or [""]:
                if len(groups) >= min(limit, 6):
                    break
                terms = topic.strip() or query
                cues = research_terms(terms)
                if not key and not cues and len(facets) == 1:
                    continue
                groups.append(self._lookup(f"{terms} {cues}".strip(), limit, mode, key))
        if len(keys) > 1 and groups:
            return _interleave(groups, limit)
        direct = self._lookup(query, limit, mode)
        if not groups:
            return direct
        return _interleave([direct, _interleave(groups, limit)], limit)

    def _lookup(self, query: str, limit: int, mode: Mode, paper_id: str = "") -> list[Chunk]:
        indices, values = bm25_query(query)
        sparse = models.SparseVector(indices=indices, values=values)
        if mode == "bm25":
            hits = self.client.query_points(self.collection, query=sparse, using="bm25", limit=limit)
        elif mode == "dense":
            hits = self.client.query_points(
                self.collection, query=self.embedder.query(query), using="dense", limit=limit
            )
        else:
            depth = max(4 * limit, 30)
            scope = _only(paper_id) if paper_id else None
            hits = self.client.query_points(
                self.collection,
                limit=limit,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                prefetch=[
                    models.Prefetch(query=self.embedder.query(query), using="dense", limit=depth, filter=scope),
                    models.Prefetch(query=sparse, using="bm25", limit=depth, filter=scope),
                ],
            )
        return [Chunk.model_validate(p.payload) for p in hits.points]

    def count(self, paper_id: str | None = None) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, count_filter=_only(paper_id) if paper_id else None).count

    def require(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        others = [c.name for c in self.client.get_collections().collections if c.name.startswith("rpa_")]
        why = (
            "the index was built with a different embedding model or chunker"
            if others
            else "nothing has been indexed yet"
        )
        raise IndexNotReady(f"{why}; run `rpa ingest`")


def _interleave(groups: list[list[Chunk]], limit: int) -> list[Chunk]:
    """Keep a place for each requested source, without repeating a shared passage."""
    selected: dict[str, Chunk] = {}
    for row in zip_longest(*groups):
        for chunk in row:
            if chunk is not None:
                selected.setdefault(chunk.chunk_id, chunk)
                if len(selected) == limit:
                    return list(selected.values())
    return list(selected.values())


def research_terms(topic: str) -> str:
    """Alternate search vocabulary only. Never add these words to evidence."""
    cues = (
        (r"\b(?:chance|significant|reliable|uncertainty)\b", "statistical significance confidence interval p-value"),
        (r"\b(?:randomness|random|sampling settings)\b", "temperature decoding sampling hyperparameters"),
        (r"\b(?:starting|initially|initializ\w*|at first)\b", "initialization initial state description"),
        (r"\b(?:how many|number of)\b.*\b(?:fetch|retrieve|return|select)\w*", "top-k retrieval parameter"),
        (
            r"\b(?:when|chronolog\w*|time)\b.*\b(?:happened|true|events?|changed)\b",
            "temporal reasoning timestamps validity",
        ),
        (r"\b(?:group\w*|belong together|organize\w*)\b", "clustering similarity assignment"),
        (r"\b(?:critique|criticize|self.review)\w*", "self reflection feedback ablation"),
        (r"\b(?:manually|by hand|themselves|human.written)\b", "manual human annotated hand-crafted baseline"),
        (
            r"\b(?:connects?|combine\w*|link\w*)\b.*\b(?:facts|documents|sources|passages)\b",
            "multi-hop reasoning example",
        ),
        (r"\b(?:runtime|how fast|how long does)\b", "latency inference time seconds"),
        (r"\b(?:weakness\w*|drawbacks?|fails?|goes wrong)\b", "limitations failure analysis errors"),
        (r"\b(?:wearable\w*|smart glasses|on.device|mobile devices?)\b", "wearable devices deployment"),
        (r"\b(?:counsell?ing|upset|supportive|emotional)\b", "empathy psychological support training"),
        (r"\b(?:chained|multi.step|multi.hop|indirect|reasoning chain)\b", "multi-hop reasoning nested retrieval"),
        (
            r"\b(?:how long|length|size)\b.*\b(?:texts?|documents?|inputs?|contexts?)\b",
            "context length tokens dataset statistics",
        ),
        (r"\b(?:other than|besides|apart from)\b", "additional tasks evaluation experiments"),
        (r"\b(?:time|when)\b.*\b(?:valid|true|expire\w*)\b", "temporal validity intervals invalidation edges"),
    )
    return " ".join(words for pattern, words in cues if re.search(pattern, topic, re.I))


def _only(paper_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))])


def connect(url: str, api_key: str, local_path: str) -> QdrantClient:
    if url:
        return QdrantClient(url=url, api_key=api_key or None, timeout=30)
    try:
        client = QdrantClient(path=local_path)
        atexit.register(client.close)  # left to the interpreter's shutdown, closing prints a stack trace
        return client
    except RuntimeError as e:
        if "already accessed" in str(e):
            raise IndexNotReady(
                "another process has the embedded index open. Stop it, or run a Qdrant server and set "
                "RPA_QDRANT_URL to share the index"
            ) from e
        raise
