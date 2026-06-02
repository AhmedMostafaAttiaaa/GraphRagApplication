"""
storage/doc_registry.py — Lightweight JSON registry for ingested documents
"""

from __future__ import annotations
import json
import os
from datetime import datetime
from pathlib import Path
from loguru import logger


REGISTRY_PATH = "./data/registry.json"


class DocRegistry:
    """
    Persists metadata about every ingested document so we can
    avoid re-indexing and show the doc list in the UI.
    """

    def __init__(self, path: str = REGISTRY_PATH):
        self._path = path
        self._docs: dict[str, dict] = {}
        self._load()

    def _load(self):
        if os.path.exists(self._path):
            with open(self._path) as f:
                self._docs = json.load(f)
        else:
            self._docs = {}

    def _save(self):
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w") as f:
            json.dump(self._docs, f, indent=2, default=str)

    def add(self, doc_id: str, filename: str, file_type: str,
            chunk_count: int, metadata: dict):
        self._docs[doc_id] = {
            "doc_id": doc_id,
            "filename": filename,
            "file_type": file_type,
            "chunk_count": chunk_count,
            "ingested_at": datetime.utcnow().isoformat(),
            "metadata": metadata,
        }
        self._save()
        logger.info(f"Registry: added {filename} ({doc_id})")

    def exists(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def get(self, doc_id: str) -> dict | None:
        return self._docs.get(doc_id)

    def all(self) -> list[dict]:
        return list(self._docs.values())

    def remove(self, doc_id: str):
        self._docs.pop(doc_id, None)
        self._save()
