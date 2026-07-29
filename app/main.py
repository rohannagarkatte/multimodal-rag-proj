import logging

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.routes import ingest, query, watch
from app.services.manifest import manifest_db

logging.basicConfig(level=logging.INFO)

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="Multimodal video RAG pipeline: audio + visual indexing, "
                 "cached hybrid search, and VLM-grounded query answers.",
    version="0.1.0",
)

app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(watch.router)
app.mount("/ui", StaticFiles(directory="app/static", html=True), name="ui")


@app.on_event("startup")
async def on_startup():
    manifest_db.init_db()


@app.get("/health")
async def health():
    return {"status": "ok", "app": settings.app_name, "environment": settings.environment}
