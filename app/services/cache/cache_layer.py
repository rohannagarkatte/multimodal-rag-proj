"""
Caching layer sitting between the query encoder and hybrid search.

Three distinct caches, each with its own key scheme and TTL because they
invalidate at different rates:

  - Query cache:     raw query string -> full QueryResponse. Fastest path,
                      shortest TTL (results should feel fresh).
  - Embedding cache:  text -> vector. Embeddings are deterministic for a
                      fixed model, so these can live much longer.
  - Result cache:     query_vector hash + filters -> ranked candidate list,
                      pre-VLM. Lets us skip the vector search + rerank
                      even when the exact query string differs but maps
                      to (near-)identical results.

Redis is used because all three are simple key -> JSON blobs with TTLs,
and it's shared across app instances (in-process dict cache would not be).
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Optional

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


class CacheLayer:
    def __init__(self):
        settings = get_settings()
        self.redis_url = settings.redis_url
        self.query_ttl = settings.query_cache_ttl_seconds
        self.embedding_ttl = settings.embedding_cache_ttl_seconds
        self.result_ttl = settings.result_cache_ttl_seconds
        self._redis = None

    async def _get_redis(self):
        if self._redis is None:
            # Real implementation:
            # import redis.asyncio as redis
            # self._redis = redis.from_url(self.redis_url, decode_responses=True)
            self._redis = _InMemoryStubRedis()  # swap for real redis client in prod
        return self._redis

    # ---- Query cache: exact query string -> final answer ----
    async def get_query_result(self, query: str, video_id: Optional[str]) -> Optional[dict]:
        r = await self._get_redis()
        key = f"qcache:{_hash(query, video_id or '*')}"
        raw = await r.get(key)
        return json.loads(raw) if raw else None

    async def set_query_result(self, query: str, video_id: Optional[str], response: dict) -> None:
        r = await self._get_redis()
        key = f"qcache:{_hash(query, video_id or '*')}"
        await r.set(key, json.dumps(response), ex=self.query_ttl)

    # ---- Embedding cache: text -> vector ----
    async def get_embedding(self, text: str) -> Optional[list[float]]:
        r = await self._get_redis()
        key = f"embcache:{_hash(text)}"
        raw = await r.get(key)
        return json.loads(raw) if raw else None

    async def set_embedding(self, text: str, vector: list[float]) -> None:
        r = await self._get_redis()
        key = f"embcache:{_hash(text)}"
        await r.set(key, json.dumps(vector), ex=self.embedding_ttl)

    # ---- Result cache: pre-VLM ranked candidates ----
    async def get_search_results(self, query_vector_hash: str, video_id: Optional[str]) -> Optional[list[dict]]:
        r = await self._get_redis()
        key = f"rescache:{_hash(query_vector_hash, video_id or '*')}"
        raw = await r.get(key)
        return json.loads(raw) if raw else None

    async def set_search_results(
        self, query_vector_hash: str, video_id: Optional[str], candidates: list[dict]
    ) -> None:
        r = await self._get_redis()
        key = f"rescache:{_hash(query_vector_hash, video_id or '*')}"
        await r.set(key, json.dumps(candidates), ex=self.result_ttl)


class _InMemoryStubRedis:
    """Drop-in stand-in so the pipeline runs end-to-end before Redis is wired up."""

    def __init__(self):
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> Optional[str]:
        return self._store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        # TTL not enforced in the stub; real Redis handles expiry.
        self._store[key] = value


cache_layer = CacheLayer()
