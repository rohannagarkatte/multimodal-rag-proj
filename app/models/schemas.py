"""
Shared request/response/data schemas.
Kept in one module so every layer (routes, services, workers) agrees on shape.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class IngestStatus(str, Enum):
    QUEUED = "queued"
    EXTRACTING_AUDIO = "extracting_audio"
    EXTRACTING_FRAMES = "extracting_frames"
    ENCODING = "encoding"
    INDEXING = "indexing"
    DONE = "done"
    FAILED = "failed"


class IngestRequest(BaseModel):
    video_url: str = Field(..., description="URL or path to the source video")
    video_id: Optional[str] = None


class IngestResponse(BaseModel):
    video_id: str
    status: IngestStatus


class WatchDirectoryRequest(BaseModel):
    directory_path: str = Field(..., description="Absolute path to a directory of videos")


class WatchedDirectory(BaseModel):
    path: str


class ScanResult(BaseModel):
    summary: dict[str, str]


class ManifestEntry(BaseModel):
    path: str
    video_id: str
    status: str
    last_ingested_at: Optional[str] = None


class TranscriptSegment(BaseModel):
    start_time: float
    end_time: float
    text: str
    speaker: Optional[str] = None


class Keyframe(BaseModel):
    timestamp: float
    frame_path: str
    scene_id: Optional[int] = None


class MultimodalChunk(BaseModel):
    """
    One indexable unit: a time-aligned slice of the video that has both
    a transcript segment and a keyframe (or either alone), plus its
    fused embedding once computed.
    """
    chunk_id: str
    video_id: str
    start_time: float
    end_time: float
    transcript: Optional[str] = None
    frame_path: Optional[str] = None
    embedding: Optional[list[float]] = None


class QueryRequest(BaseModel):
    query: str
    video_id: Optional[str] = None  # restrict search to one video, or None for the whole corpus
    top_k: int = 10


class SearchCandidate(BaseModel):
    chunk_id: str
    video_id: str
    start_time: float
    end_time: float
    transcript: Optional[str] = None
    frame_path: Optional[str] = None
    score: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    clips: list[SearchCandidate]
    cached: bool = False
    generated_at: datetime = Field(default_factory=datetime.utcnow)
