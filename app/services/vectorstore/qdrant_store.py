"""
Thin wrapper around the Qdrant client so the rest of the app depends on
our interface, not qdrant-client directly (makes it swappable later).
"""
from __future__ import annotations

import logging

from app.core.config import get_settings
from app.models.schemas import MultimodalChunk, SearchCandidate

logger = logging.getLogger(__name__)


class QdrantStore:
    def __init__(self):
        settings = get_settings()
        self.host = settings.qdrant_host
        self.port = settings.qdrant_port
        self.collection = settings.qdrant_collection
        self.embedding_dim = settings.embedding_dim
        self._client = None

    def _get_client(self):
        if self._client is None:
            # Real implementation:
            # from qdrant_client import QdrantClient
            # self._client = QdrantClient(host=self.host, port=self.port)
            self._client = "stub-qdrant-client"
        return self._client

    def ensure_collection(self) -> None:
        self._get_client()
        # Real implementation:
        # from qdrant_client.models import Distance, VectorParams
        # client.recreate_collection(
        #     collection_name=self.collection,
        #     vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
        # )
        logger.info("Ensured Qdrant collection '%s' (stub)", self.collection)

    def upsert_chunks(self, chunks: list[MultimodalChunk]) -> None:
        self._get_client()
        # Real implementation:
        # from qdrant_client.models import PointStruct
        # points = [
        #     PointStruct(id=c.chunk_id, vector=c.embedding, payload=c.model_dump(exclude={"embedding"}))
        #     for c in chunks
        # ]
        # client.upsert(collection_name=self.collection, points=points)
        logger.info("Upserted %d chunks into Qdrant (stub)", len(chunks))

    def dense_search(
        self, query_vector: list[float], top_k: int, video_id: str | None = None
    ) -> list[SearchCandidate]:
        self._get_client()
        # Real implementation:
        # query_filter = Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]) if video_id else None
        # hits = client.search(collection_name=self.collection, query_vector=query_vector,
        #                       limit=top_k, query_filter=query_filter)
        # return [SearchCandidate(**hit.payload, score=hit.score) for hit in hits]
        return [
            SearchCandidate(
                chunk_id="stub-chunk-1",
                video_id=video_id or "stub-video",
                start_time=0.0,
                end_time=4.5,
                transcript="[stub transcript segment 1]",
                frame_path="stub/frame_0000.jpg",
                score=0.91,
            )
        ][:top_k]


qdrant_store = QdrantStore()
