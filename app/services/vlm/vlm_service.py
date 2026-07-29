"""
Vision-Language Model layer: takes the top ranked candidates (transcript
text + keyframe images) and synthesizes a grounded natural-language
answer, streamed back to the client token-by-token.

`vlm_provider` in settings picks the backend so you can start on a free/
local model and swap to a hosted API later without touching callers.
"""
from __future__ import annotations

import logging
from typing import AsyncGenerator

from app.core.config import get_settings
from app.models.schemas import SearchCandidate

logger = logging.getLogger(__name__)


class VLMService:
    def __init__(self):
        settings = get_settings()
        self.provider = settings.vlm_provider
        self.model_name = settings.vlm_model_name

    def _build_prompt(self, query: str, candidates: list[SearchCandidate]) -> str:
        context_lines = [
            f"[{c.start_time:.1f}s-{c.end_time:.1f}s] {c.transcript or '(visual only)'}"
            for c in candidates
        ]
        context = "\n".join(context_lines)
        return (
            "Answer the question using only the video context below. "
            "Cite timestamps.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}"
        )

    async def generate(self, query: str, candidates: list[SearchCandidate]) -> str:
        """Non-streaming convenience wrapper (used by the plain JSON endpoint)."""
        chunks = [c async for c in self.generate_stream(query, candidates)]
        return "".join(chunks)

    async def generate_stream(
        self, query: str, candidates: list[SearchCandidate]
    ) -> AsyncGenerator[str, None]:
        prompt = self._build_prompt(query, candidates)
        logger.info("Generating VLM response via provider=%s (stub)", self.provider)

        if self.provider == "openai":
            # Real implementation: stream from an OpenAI-compatible VLM
            # (e.g. gpt-4o) with the keyframe images attached as image_url parts.
            pass
        elif self.provider == "anthropic":
            # Real implementation: stream from the Claude API with the
            # keyframe images attached as base64 image blocks.
            pass
        elif self.provider == "local":
            # Real implementation: local model, e.g. LLaVA / Qwen-VL via
            # transformers or vLLM.
            pass

        stub_answer = (
            f"[stub answer] Based on {len(candidates)} matching clip(s), "
            f"here is a placeholder response to: '{query}'."
        )
        for word in stub_answer.split(" "):
            yield word + " "


vlm_service = VLMService()
