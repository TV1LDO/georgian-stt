"""Small web UI:  uvicorn georgian_stt.web.app:app --reload  ->  http://127.0.0.1:8000"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.concurrency import run_in_threadpool

from ..exporters import to_srt
from ..summarizer import get_summarizer
from ..transcriber import WhisperTranscriber

ALLOWED = {".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".webm", ".mp4", ".mkv"}
MAX_BYTES = 200 * 1024 * 1024  # 200 MB
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Georgian STT")
# One shared model: loading Whisper is slow, so do it once per process.
app.state.transcriber = WhisperTranscriber(model_size=os.environ.get("GEORGIAN_STT_MODEL", "small"))


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/transcribe")
async def transcribe(request: Request, file: UploadFile = File(...), summary: str = "auto"):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(ALLOWED))}")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        if path.stat().st_size > MAX_BYTES:
            raise HTTPException(413, "File is larger than 200 MB")
        if path.stat().st_size == 0:
            raise HTTPException(400, "File is empty")
        # Whisper is CPU-heavy and blocking: run it off the event loop.
        t = await run_in_threadpool(request.app.state.transcriber.transcribe, path)

    result = t.to_dict()
    result["srt"] = to_srt(t)
    if summary != "none":
        result["summary"] = await run_in_threadpool(get_summarizer(summary).summarize, t)
    return result
