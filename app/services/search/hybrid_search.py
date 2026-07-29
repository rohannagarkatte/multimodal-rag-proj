"""
Hybrid search = dense vector search (semantic) + sparse keyword search
(BM25-style, catches exact terms/names dense embeddings miss), fused
with reciprocal rank fusion (RRF).
"""
from __future__ import annotations

import logging

from app.core.config import get_settings
from app.models.schemas import SearchCandidate
from app.services.vectorstore.qdrant_store import qdrant_store

logger = logging.getLogger(__name__)


class HybridSearch:
    def __init__(self):
        settings = get_settings()
        self.dense_top_k = settings.dense_search_top_k
        self.sparse_top_k = settings.sparse_search_top_k
        self.dense_weight = settings.dense_weight

    def _sparse_search(self, query: str, top_k: int, video_id: str | None) -> list[SearchCandidate]:
        """
        Real implementation: BM25 over transcript text, e.g. via
        Qdrant's built-in sparse vectors, or a separate Elasticsearch/
        OpenSearch/Whoosh index keyed by chunk_id.
        """
        logger.info("Running sparse search for %r (stub)", query)
        return []

    def _reciprocal_rank_fusion(
        self,
        dense: list[SearchCandidate],
        sparse: list[SearchCandidate],
        k: int = 60,
    ) -> list[SearchCandidate]:
        scores: dict[str, float] = {}
        candidates: dict[str, SearchCandidate] = {}

        for rank, cand in enumerate(dense):
            scores[cand.chunk_id] = scores.get(cand.chunk_id, 0) + self.dense_weight / (k + rank + 1)
            candidates[cand.chunk_id] = cand

        for rank, cand in enumerate(sparse):
            scores[cand.chunk_id] = scores.get(cand.chunk_id, 0) + (1 - self.dense_weight) / (k + rank + 1)
            candidates.setdefault(cand.chunk_id, cand)

        ranked_ids = sorted(scores, key=scores.get, reverse=True)
        results = []
        for cid in ranked_ids:
            c = candidates[cid]
            c.score = scores[cid]
            results.append(c)
        return results

    def search(
        self, query_vector: list[float], query_text: str, top_k: int, video_id: str | None = None
    ) -> list[SearchCandidate]:
        dense_results = qdrant_store.dense_search(query_vector, self.dense_top_k, video_id)
        sparse_results = self._sparse_search(query_text, self.sparse_top_k, video_id)
        fused = self._reciprocal_rank_fusion(dense_results, sparse_results)
        return fused[:top_k]


hybrid_search = HybridSearch()
