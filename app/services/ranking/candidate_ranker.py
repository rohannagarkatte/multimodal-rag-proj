"""
Reranks the fused hybrid-search candidates before they're handed to the
VLM. A cross-encoder here (query + candidate text -> relevance score)
typically buys a noticeable precision bump over raw vector similarity
because it can attend to query and candidate jointly.
"""
from __future__ import annotations

import logging

from app.core.config import get_settings
from app.models.schemas import SearchCandidate

logger = logging.getLogger(__name__)


class CandidateRanker:
    def __init__(self):
        settings = get_settings()
        self.rerank_top_k = settings.rerank_top_k
        self._cross_encoder = None

    def _load_cross_encoder(self):
        if self._cross_encoder is None:
            # Real implementation:
            # from sentence_transformers import CrossEncoder
            # self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            self._cross_encoder = "stub-cross-encoder"
        return self._cross_encoder

    def rerank(self, query: str, candidates: list[SearchCandidate]) -> list[SearchCandidate]:
        self._load_cross_encoder()
        if not candidates:
            return []
        # Real implementation:
        # pairs = [(query, c.transcript or "") for c in candidates]
        # scores = self._cross_encoder.predict(pairs)
        # for c, s in zip(candidates, scores): c.score = float(s)
        ranked = sorted(candidates, key=lambda c: c.score, reverse=True)
        return ranked[: self.rerank_top_k]


candidate_ranker = CandidateRanker()
