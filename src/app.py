"""FastAPI backend for The Pensieve Harry Potter RAG."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import BASE_DIR, BOOK_CATALOG, settings
from src.rag_graph import PensieveGraph
from src.retriever import PensieveRetriever


STATIC_DIR = BASE_DIR / "static"


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1500)
    mode: Literal["auto", "oracle", "timeline", "quote", "fact_check"] = "auto"
    max_book: int = Field(default=7, ge=1, le=7)
    include_cursed_child: bool = True


class AskResponse(BaseModel):
    query: str
    effective_mode: str
    verdict: str = ""
    answer: str
    citations: list[dict[str, Any]]
    trace: list[str]
    elapsed_ms: int


_retriever = PensieveRetriever(settings)
_graph: PensieveGraph | None = None


def get_graph() -> PensieveGraph:
    global _graph
    if _graph is None:
        _graph = PensieveGraph(retriever=_retriever, cfg=settings)
    return _graph


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.qdrant_path.exists() and settings.parents_db_path.exists():
        try:
            _retriever.ensure_loaded()
            get_graph()
        except Exception as exc:
            print(f"[Startup] Deferred model load warning: {exc}")
    yield


app = FastAPI(title="The Pensieve — Harry Potter Canon RAG", version="1.0.0", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_home() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health() -> dict[str, Any]:
    index_ready = settings.qdrant_path.exists() and settings.parents_db_path.exists() and settings.bm25_path.exists()
    manifest = {}
    if settings.manifest_path.exists():
        manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
    return {
        "status": "ok" if index_ready else "index_missing",
        "index_ready": index_ready,
        "cuda_available": torch.cuda.is_available(),
        "groq_configured": bool(settings.groq_api_key),
        "fast_model": settings.groq_fast_model,
        "main_model": settings.groq_main_model,
        "total_parents": manifest.get("total_parents", 0),
        "total_children": manifest.get("total_children", 0),
    }


@app.get("/api/books")
def list_books() -> dict[str, Any]:
    if settings.manifest_path.exists():
        manifest = json.loads(settings.manifest_path.read_text(encoding="utf-8"))
        return {"indexed": True, "books": manifest.get("books", [])}
    return {
        "indexed": False,
        "books": [
            {
                "book_id": b.book_id,
                "short_code": b.short_code,
                "title": b.title,
                "canon_tier": b.canon_tier,
                "doc_format": b.doc_format,
            }
            for b in BOOK_CATALOG
        ],
    }


@app.post("/api/ask", response_model=AskResponse)
def ask_pensieve(req: AskRequest) -> AskResponse:
    if not (settings.qdrant_path.exists() and settings.parents_db_path.exists()):
        raise HTTPException(
            status_code=503,
            detail="The Pensieve index has not been built yet. Run `python scripts/build_index.py` first.",
        )
    t0 = time.time()
    result = get_graph().ask(
        query=req.query.strip(),
        mode=req.mode,
        max_book=req.max_book,
        include_cursed_child=req.include_cursed_child,
    )
    elapsed_ms = int((time.time() - t0) * 1000)
    return AskResponse(
        query=req.query,
        effective_mode=result.get("effective_mode", req.mode),
        verdict=result.get("verdict", ""),
        answer=result.get("answer", ""),
        citations=result.get("passages", []),
        trace=result.get("trace", []),
        elapsed_ms=elapsed_ms,
    )


@app.get("/api/passage/{parent_id}")
def get_passage(parent_id: str) -> dict[str, Any]:
    passage = _retriever.get_passage(parent_id)
    if passage is None:
        raise HTTPException(status_code=404, detail=f"Passage '{parent_id}' not found.")
    return passage.to_dict()
