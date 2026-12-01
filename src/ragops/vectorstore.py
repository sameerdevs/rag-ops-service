"""Thin wrapper around Qdrant so the rest of the app does not depend on its SDK."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from ragops.embeddings import Embedder, chunk_text
from ragops.schemas import IngestDocument


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    score: float


class VectorStore:
    def __init__(self, location: str, collection: str, embedder: Embedder) -> None:
        if location == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=location)
        self.collection = collection
        self.embedder = embedder
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE),
            )

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception:
            return False

    def upsert(self, docs: list[IngestDocument]) -> int:
        points: list[qm.PointStruct] = []
        for doc in docs:
            chunks = chunk_text(doc.text)
            vectors = self.embedder.embed(chunks)
            for i, (chunk, vec) in enumerate(zip(chunks, vectors, strict=True)):
                # Deterministic IDs make re-ingestion idempotent (same doc -> same points).
                pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.doc_id}#{i}"))
                points.append(
                    qm.PointStruct(
                        id=pid,
                        vector=vec,
                        payload={"doc_id": doc.doc_id, "title": doc.title, "text": chunk},
                    )
                )
        if points:
            self.client.upsert(self.collection, points=points)
        return len(points)

    def search(self, query: str, top_k: int) -> list[Hit]:
        vec = self.embedder.embed([query])[0]
        result = self.client.query_points(self.collection, query=vec, limit=top_k)
        return [
            Hit(
                doc_id=str(p.payload.get("doc_id", "")),
                title=str(p.payload.get("title", "")),
                text=str(p.payload.get("text", "")),
                score=float(p.score),
            )
            for p in result.points
            if p.payload is not None
        ]
