"""
Celery app: handles batch/background ingestion jobs and the daily directory
scan, decoupled from the FastAPI request/response cycle.

Run a worker:
    celery -A app.celery_app worker --loglevel=info --pool=solo   # Windows
    celery -A app.celery_app worker --loglevel=info                # Linux/Mac

Run the beat scheduler (separate process, triggers the daily scan):
    celery -A app.celery_app beat --loglevel=info
"""
from __future__ import annotations

from celery import Celery
from celery.schedules import crontab

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "video_rag_pipeline",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
)

celery_app.conf.beat_schedule = {
    "daily-directory-scan": {
        "task": "app.tasks.scan_watched_directories",
        "schedule": crontab(hour=settings.daily_scan_hour_utc, minute=0),
    },
}
