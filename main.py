"""
main.py — FastAPI server for Graph RAG system
"""

from __future__ import annotations
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from loguru import logger

from config import UPLOAD_CONFIG
from ingestion.pipeline import IngestionPipeline
from query.pipeline import QueryPipeline
from chat.history import ChatHistory
from storage.doc_registry import DocRegistry

# ── App setup ─────────────────────────────────────────────────────────────

app = FastAPI(title="Graph RAG", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static UI files
app.mount("/static", StaticFiles(directory="static"), name="static")

# ── Shared state (singletons) ─────────────────────────────────────────────

ingestion = IngestionPipeline()
registry = DocRegistry()
chat_history = ChatHistory()
query_pipe = QueryPipeline(
    graph=ingestion.graph,
    vector_store=ingestion.vector_store,
    registry=registry,
)

os.makedirs(UPLOAD_CONFIG["upload_dir"], exist_ok=True)

# ── Pydantic models ───────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    session_id: str
    message: str

class RenameRequest(BaseModel):
    title: str

class CreateSessionRequest(BaseModel):
    title: Optional[str] = "New Chat"

# ── Root ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse("static/index.html")

# ── Document endpoints ────────────────────────────────────────────────────

@app.post("/api/documents/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    ext = Path(file.filename).suffix.lower()
    if ext not in UPLOAD_CONFIG["allowed_types"]:
        raise HTTPException(400, f"Unsupported file type: {ext}. "
                                 f"Allowed: {UPLOAD_CONFIG['allowed_types']}")

    max_bytes = UPLOAD_CONFIG["max_file_size_mb"] * 1024 * 1024
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(400, f"File too large (max {UPLOAD_CONFIG['max_file_size_mb']} MB)")

    # Save to disk
    save_path = os.path.join(UPLOAD_CONFIG["upload_dir"], file.filename)
    with open(save_path, "wb") as f:
        f.write(content)

    # Run ingestion in background
    background_tasks.add_task(_run_ingestion, save_path)

    return {"status": "queued", "filename": file.filename}


def _run_ingestion(file_path: str):
    try:
        summary = ingestion.ingest(file_path)
        logger.info(f"Background ingestion done: {summary}")
    except Exception as e:
        logger.error(f"Ingestion failed for {file_path}: {e}")


@app.get("/api/documents")
def list_documents():
    return registry.all()


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    ingestion.vector_store.delete_doc(doc_id)
    registry.remove(doc_id)
    return {"status": "deleted", "doc_id": doc_id}

# ── Chat session endpoints ────────────────────────────────────────────────

@app.post("/api/sessions")
def create_session(req: CreateSessionRequest):
    session = chat_history.create_session(req.title)
    return session


@app.get("/api/sessions")
def list_sessions():
    return chat_history.list_sessions()


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    session = chat_history.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return session


@app.patch("/api/sessions/{session_id}/rename")
def rename_session(session_id: str, req: RenameRequest):
    ok = chat_history.rename_session(session_id, req.title)
    if not ok:
        raise HTTPException(404, "Session not found")
    return {"status": "renamed"}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    ok = chat_history.delete_session(session_id)
    if not ok:
        raise HTTPException(404, "Session not found")
    return {"status": "deleted"}


# ── Query endpoint ────────────────────────────────────────────────────────

@app.post("/api/query")
async def query(req: QueryRequest):
    if registry.all().__len__() == 0 and ingestion.vector_store.count() == 0:
        raise HTTPException(400, "No documents ingested yet. Upload files first.")

    # Save user message
    chat_history.add_message(req.session_id, "user", req.message)

    # Get conversation context
    history = chat_history.get_history_for_llm(req.session_id, window=10)
    # Remove the last message (just added) to avoid duplication in context
    history = history[:-1]

    # Run RAG pipeline
    try:
        result = query_pipe.query(
            user_query=req.message,
            chat_history=history,
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(500, f"Query failed: {str(e)}")

    # Save assistant response
    metadata = {
        "sources": [s["chunk_id"] for s in result["sources"]],
        "graph_entities": result["graph_entities"],
        "graph_path": result["graph_path"],
    }
    chat_history.add_message(
        req.session_id, "assistant", result["answer"], metadata
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "graph_entities": result["graph_entities"],
        "graph_path": result["graph_path"],
        "session_id": req.session_id,
    }


# ── Graph stats endpoint ──────────────────────────────────────────────────

@app.get("/api/graph/stats")
def graph_stats():
    return ingestion.graph.stats()


@app.get("/api/graph/data")
def graph_data():
    """Return graph as nodes/edges for frontend visualisation."""
    G = ingestion.graph.graph
    nodes = []
    for nid, data in G.nodes(data=True):
        nodes.append({
            "id": nid,
            "label": data.get("label", nid[:8]),
            "type": data.get("node_type", "UNKNOWN"),
            "entity_type": data.get("entity_type", ""),
        })
    edges = []
    for u, v, data in G.edges(data=True):
        edges.append({
            "from": u,
            "to": v,
            "type": data.get("edge_type", ""),
            "weight": data.get("weight", 1.0),
        })
    return {"nodes": nodes[:500], "edges": edges[:1000]}  # cap for UI


# ── Health ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "documents": len(registry.all()),
        "vector_chunks": ingestion.vector_store.count(),
        "graph": ingestion.graph.stats(),
    }
