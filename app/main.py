import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging

setup_logging()
settings = get_settings()
os.makedirs(settings.vector_db_dir, exist_ok=True)
os.makedirs(settings.upload_dir, exist_ok=True)

app = FastAPI(title="Production RAG Agent API", version="1.0.0")
app.include_router(router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def home() -> FileResponse:
    ui_path = Path(__file__).parent / "ui" / "index.html"
    return FileResponse(ui_path)
