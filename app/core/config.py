"""
Centralized configuration. Loaded from environment variables (.env),
so the same code runs unchanged in dev, Docker, or CI.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- General ---
    app_name: str = "Video RAG Pipeline"
    environment: str = "development"

    # --- Whisper (audio transcription) ---
    whisper_model_size: str = "base"          # tiny/base/small/medium/large-v3
    whisper_device: str = "cpu"                # "cuda" if a GPU is available

    # --- Keyframe sampling ---
    keyframe_interval_seconds: float = 2.0     # sample 1 frame every N seconds
    keyframe_scene_threshold: float = 0.35     # scene-change sensitivity (0-1)

    # --- Encoders ---
    text_encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vision_encoder_model: str = "openai/clip-vit-base-patch32"
    embedding_dim: int = 512                   # must match vision/text encoder fusion dim

    # --- Qdrant ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "video_segments"

    # --- Redis (caching layer) ---
    redis_url: str = "redis://localhost:6379/0"
    query_cache_ttl_seconds: int = 300
    embedding_cache_ttl_seconds: int = 3600
    result_cache_ttl_seconds: int = 120

    # --- Hybrid search ---
    dense_search_top_k: int = 50
    sparse_search_top_k: int = 50
    rerank_top_k: int = 10
    dense_weight: float = 0.7                  # dense vs sparse fusion weight

    # --- VLM (Vision-Language Model for final answer synthesis) ---
    vlm_provider: str = "stub"                 # "stub" | "openai" | "anthropic" | "local"
    vlm_model_name: str = "stub-vlm-v1"

    # --- Manifest DB (tracks which files have already been ingested) ---
    manifest_db_path: str = "data/manifest.db"
    video_extensions: str = ".mp4,.mov,.mkv,.avi,.webm"
    hash_sample_bytes: int = 1_000_000          # bytes sampled from start/middle/end for change detection

    # --- Celery (batch ingestion + daily directory scan) ---
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/1"
    daily_scan_hour_utc: int = 2                # hour of day (UTC) the scheduled scan runs

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
