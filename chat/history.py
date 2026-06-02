"""
chat/history.py — Server-side chat history store (JSON files per session)
"""

from __future__ import annotations
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
from loguru import logger


CHAT_DIR = "./data/chats"


class ChatHistory:
    """
    Stores chat sessions as individual JSON files under ./data/chats/.
    Each session: { id, title, created_at, updated_at, messages[] }
    Each message: { id, role, content, timestamp, metadata? }
    """

    def __init__(self, chat_dir: str = CHAT_DIR):
        self._dir = Path(chat_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    # ── Session CRUD ──────────────────────────────────────────────────────

    def create_session(self, title: str = "New Chat") -> dict:
        session_id = str(uuid.uuid4())
        session = {
            "id": session_id,
            "title": title,
            "created_at": _now(),
            "updated_at": _now(),
            "messages": [],
        }
        self._save(session)
        logger.debug(f"New chat session: {session_id}")
        return session

    def get_session(self, session_id: str) -> Optional[dict]:
        path = self._path(session_id)
        if not path.exists():
            return None
        with open(path) as f:
            return json.load(f)

    def list_sessions(self) -> list[dict]:
        """Return all sessions sorted by updated_at descending."""
        sessions = []
        for p in self._dir.glob("*.json"):
            try:
                with open(p) as f:
                    s = json.load(f)
                # Return summary (no messages array)
                sessions.append({
                    "id": s["id"],
                    "title": s["title"],
                    "created_at": s["created_at"],
                    "updated_at": s["updated_at"],
                    "message_count": len(s.get("messages", [])),
                })
            except Exception:
                pass
        return sorted(sessions, key=lambda x: x["updated_at"], reverse=True)

    def rename_session(self, session_id: str, title: str) -> bool:
        session = self.get_session(session_id)
        if not session:
            return False
        session["title"] = title
        session["updated_at"] = _now()
        self._save(session)
        return True

    def delete_session(self, session_id: str) -> bool:
        path = self._path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False

    # ── Message operations ────────────────────────────────────────────────

    def add_message(self, session_id: str, role: str, content: str,
                    metadata: Optional[dict] = None) -> Optional[dict]:
        session = self.get_session(session_id)
        if not session:
            return None

        msg = {
            "id": str(uuid.uuid4()),
            "role": role,          # "user" | "assistant"
            "content": content,
            "timestamp": _now(),
            "metadata": metadata or {},
        }
        session["messages"].append(msg)
        session["updated_at"] = _now()

        # Auto-title from first user message
        if role == "user" and session["title"] == "New Chat":
            session["title"] = content[:60] + ("…" if len(content) > 60 else "")

        self._save(session)
        return msg

    def get_messages(self, session_id: str,
                     last_n: Optional[int] = None) -> list[dict]:
        session = self.get_session(session_id)
        if not session:
            return []
        msgs = session.get("messages", [])
        if last_n:
            return msgs[-last_n:]
        return msgs

    def get_history_for_llm(self, session_id: str,
                             window: int = 10) -> list[dict]:
        """Return last `window` messages as {role, content} dicts."""
        msgs = self.get_messages(session_id, last_n=window)
        return [{"role": m["role"], "content": m["content"]} for m in msgs]

    # ── Internal ──────────────────────────────────────────────────────────

    def _path(self, session_id: str) -> Path:
        return self._dir / f"{session_id}.json"

    def _save(self, session: dict):
        with open(self._path(session["id"]), "w") as f:
            json.dump(session, f, indent=2, default=str)


def _now() -> str:
    return datetime.utcnow().isoformat() + "Z"
