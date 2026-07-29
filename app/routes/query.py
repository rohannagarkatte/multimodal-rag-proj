from __future__ import annotations

import hashlib
import json
import logging

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.models.schemas import QueryRequest, QueryResponse, SearchCandidate
from app.services.cache.cache_layer import cache_layer
from app.services.encoders.text_encoder import text_encoder
from app.services.ranking.candidate_ranker import candidate_ranker
from app.services.search.hybrid_search import hybrid_search
from app.services.vlm.vlm_service import vlm_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["query"])


async def _get_query_embedding(query: str) -> list[float]:
    cached = await cache_layer.get_embedding(query)
    if cached is not None:
        return cached
    vector = text_encoder.encode(query)
    await cache_layer.set_embedding(query, vector)
    return vector


async def _get_ranked_candidates(request: QueryRequest, query_vector: list[float]) -> list[SearchCandidate]:
    vector_hash = hashlib.sha256(json.dumps(query_vector).encode()).hexdigest()[:24]
    cached = await cache_layer.get_search_results(vector_hash, request.video_id)
    if cached is not None:
        return [SearchCandidate(**c) for c in cached]

    candidates = hybrid_search.search(
        query_vector, request.query, request.top_k, request.video_id
    )
    ranked = candidate_ranker.rerank(request.query, candidates)
    await cache_layer.set_search_results(
        vector_hash, request.video_id, [c.model_dump() for c in ranked]
    )
    return ranked


@router.post("", response_model=QueryResponse)
async def query_video(request: QueryRequest) -> QueryResponse:
    cached_response = await cache_layer.get_query_result(request.query, request.video_id)
    if cached_response is not None:
        return QueryResponse(**{**cached_response, "cached": True})

    query_vector = await _get_query_embedding(request.query)
    ranked = await _get_ranked_candidates(request, query_vector)
    answer = await vlm_service.generate(request.query, ranked)

    response = QueryResponse(query=request.query, answer=answer, clips=ranked, cached=False)
    await cache_layer.set_query_result(
        request.query, request.video_id, response.model_dump(mode="json")
    )
    return response


@router.post("/stream")
async def query_video_stream(request: QueryRequest):
    query_vector = await _get_query_embedding(request.query)
    ranked = await _get_ranked_candidates(request, query_vector)

    async def event_generator():
        # Send the matching clips first so the UI can render them
        # immediately, then stream the answer tokens as they arrive.
        yield json.dumps({"type": "clips", "data": [c.model_dump() for c in ranked]}) + "\n"
        async for token in vlm_service.generate_stream(request.query, ranked):
            yield json.dumps({"type": "token", "data": token}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")
