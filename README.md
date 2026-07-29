# Video RAG Pipeline

A multimodal Retrieval-Augmented Generation system for video: it ingests video files, transcribes and visually samples them, embeds both modalities into a shared vector space, and answers natural-language queries by retrieving the most relevant moments and generating a grounded response with a Vision-Language Model (VLM).

## Architecture

```
                    VIDEO INPUT
                        |
          +-------------+-------------+
          |                           |
      AUDIO TRACK                VIDEO TRACK
          |                           |
   Whisper STT Engine          Keyframe Sampler
          |                           |
     Text Encoder                Vision Encoder
          |                           |
          +-------------+-------------+
                        |
              Multimodal Embeddings
                        |
                 Qdrant Vector DB

                  QUERY PIPELINE
                        |
                   User Query
                        |
                  Query Encoder
                        |
              CACHING LAYER
       (Query Cache / Embedding Cache / Result Cache)
                        |
              Hybrid Vector Search
                        |
                Candidate Ranker
                        |
           Vision-Language Model (VLM)
                        |
            Streamed Response + Clips
```

## Stack (defaults — all swappable)

| Stage | Default | Swap-in alternative |
|---|---|---|
| STT | `faster-whisper` (local) | OpenAI Whisper API |
| Vision encoder | CLIP (`open_clip`, local) | Cloud embedding API |
| Text encoder | `sentence-transformers` | OpenAI/Cohere embeddings |
| Vector DB | Qdrant (Docker) | Pinecone/Weaviate |
| Cache | Redis | In-memory / Memcached |
| VLM | stub interface | GPT-4o / Claude / LLaVA |

Every external dependency sits behind a thin interface in `app/ingestion/`, `app/query/`, and `app/storage/` so you can swap local models for hosted APIs without touching the pipeline logic.

## Project layout

```
app/
  main.py                FastAPI app entrypoint, mounts routers + static UI
  celery_app.py          Celery app + daily Beat schedule
  tasks.py               Celery tasks: single-video ingest, directory scan
  core/config.py         Settings (env-driven)
  static/index.html      Web UI: watch a directory, view status, query
  models/schemas.py      Pydantic request/response + internal data models
  services/
    audio/whisper_service.py       Whisper-based transcription
    video/keyframe_sampler.py      Extracts keyframes at intervals
    encoders/vision_encoder.py     Frame -> embedding vector
    encoders/text_encoder.py       Text segment -> embedding vector
    embeddings/multimodal_embedder.py  Fuses audio+video into one vector
    vectorstore/qdrant_store.py    Qdrant client wrapper (upsert/search)
    cache/cache_layer.py           Query/embedding/result caching (Redis)
    search/hybrid_search.py        Dense + keyword hybrid search
    ranking/candidate_ranker.py    Re-ranks candidates before VLM
    vlm/vlm_service.py             VLM interface for grounded answers
    manifest/manifest_db.py        SQLite: tracks ingested files + watched dirs
    discovery/directory_scanner.py Diffs a folder's videos against the manifest
  routes/
    ingest.py     POST /ingest, GET /ingest/{id}/status
    query.py      POST /query, POST /query/stream
    watch.py      POST/GET/DELETE /watch, /watch/scan-now, /watch/manifest
  workers/
    ingestion_worker.py   The actual per-video pipeline (called by tasks.py)
```

## Setup

### Without Docker (Windows-friendly, stub mode)

Everything below runs with zero real infra — Qdrant/Redis calls are stubbed, so you can develop the pipeline shape before installing anything heavy.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Open `http://localhost:8000/ui/` for the web UI, or `http://localhost:8000/docs` for the raw API.

### With Docker (real Qdrant, Redis, Celery worker + beat)

```bash
docker compose up -d          # Qdrant, Redis, Celery worker, Celery beat
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

### Running Celery manually (no Docker, e.g. local dev on Windows)

You still need a real Redis instance for Celery's broker (Celery tasks are enqueued for real even in "stub mode" — only the model calls inside the pipeline are stubbed). Install Redis locally or run just `docker run -p 6379:6379 redis:7-alpine`, then in two separate terminals:

```powershell
celery -A app.celery_app worker --loglevel=info --pool=solo   # Windows needs --pool=solo
celery -A app.celery_app beat --loglevel=info                  # triggers the daily scan
```

## Directory watching (batch ingestion)

From the UI (`/ui/`) or via API:

```bash
curl -X POST http://localhost:8000/watch \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/path/to/videos"}'
```

This registers the directory and immediately enqueues any video files in it. From then on, Celery Beat re-scans every watched directory once a day (`daily_scan_hour_utc` in `.env`, default 02:00 UTC) and enqueues only files that are new or have actually-changed content — already-ingested files are skipped. Trigger an out-of-schedule scan any time with `POST /watch/scan-now`.

**Change detection is content-based, not timestamp-based.** Each file is fingerprinted by size plus sampled chunks (start/middle/end, `hash_sample_bytes` in `.env`, default 1MB each) hashed with SHA-256 — cheap even on multi-GB videos since it never reads the whole file. This means: touching a file's mtime without changing its bytes never triggers a wasted re-ingestion, and a genuinely modified file gets caught even if something preserved or spoofed its timestamp. Verified directly: touching mtime alone → 0 files queued; changing content while forcing mtime backward → still queued.

Ingestion status for every known file lives in a local SQLite manifest (`data/manifest.db` by default) rather than in memory, so it survives restarts and is visible from both the API process and the Celery worker.

## API

**Ingest a video**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/video.mp4"
```

**Query**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "when does the presenter mention pricing?"}'
```

## What's stubbed vs real

- **Real, working locally out of the box**: audio extraction (ffmpeg), keyframe sampling (OpenCV), text embeddings (sentence-transformers), Qdrant upsert/search, Redis caching layer.
- **Stubbed with a clear interface to fill in**: STT and vision-encoder model loading (point at faster-whisper / open_clip or a cloud API), VLM call (point at GPT-4o, Claude, or a local LLaVA server).

This split lets the whole pipeline run end-to-end on day one with placeholder outputs, and lets you swap in real models one stage at a time.

## Next steps to extend this into a full project

1. Wire real model weights into `vision_encoder.py` and `stt.py`.
2. Add scene-cut detection (e.g. `PySceneDetect`) to `keyframe_sampler.py` instead of fixed-interval sampling.
3. Implement streaming responses in `routes/query.py` using `StreamingResponse`.
4. Add a job queue (Celery/RQ) in `workers/` for long-running ingestion instead of FastAPI `BackgroundTasks`.
5. Add auth, rate limiting, and structured logging for a production-grade demo.
6. Write evals: retrieval precision@k on a labeled query set, to have a metric to put on your resume.
