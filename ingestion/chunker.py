"""
ingestion/chunker.py — Text chunking strategies
"""

import re
import uuid
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from config import CHUNK_CONFIG


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    position: int                    # index in document
    section_title: Optional[str]
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "position": self.position,
            "section_title": self.section_title,
            "metadata": self.metadata,
        }


class Chunker:
    def __init__(self,
                 chunk_size: int = CHUNK_CONFIG["chunk_size"],
                 chunk_overlap: int = CHUNK_CONFIG["chunk_overlap"],
                 min_chunk_size: int = CHUNK_CONFIG["min_chunk_size"]):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    # ── Public entry point ────────────────────────────────────────────────
    def chunk_document(self, doc_id: str, sections: list[dict],
                       full_text: str) -> list[Chunk]:
        """
        Use semantic chunking (by section) when sections are available,
        otherwise fall back to recursive word-based chunking.
        """
        if sections and len(sections) > 1:
            return self._semantic_chunk(doc_id, sections)
        return self._recursive_chunk(doc_id, full_text, section_title=None)

    # ── Semantic (by section/header) ─────────────────────────────────────
    def _semantic_chunk(self, doc_id: str, sections: list[dict]) -> list[Chunk]:
        chunks: list[Chunk] = []
        position = 0

        for section in sections:
            title = section.get("title", "")
            content = section.get("content", "")
            if not content.strip():
                continue

            words = content.split()
            if len(words) <= self.chunk_size:
                # Section fits in one chunk
                if len(words) >= self.min_chunk_size:
                    chunks.append(self._make_chunk(doc_id, content, position, title))
                    position += 1
            else:
                # Section too large — sub-chunk it
                sub_chunks = self._recursive_chunk(doc_id, content,
                                                   section_title=title,
                                                   start_position=position)
                chunks.extend(sub_chunks)
                position += len(sub_chunks)

        logger.debug(f"Semantic chunking → {len(chunks)} chunks for doc {doc_id}")
        return chunks

    # ── Recursive word-based ──────────────────────────────────────────────
    def _recursive_chunk(self, doc_id: str, text: str,
                         section_title: Optional[str],
                         start_position: int = 0) -> list[Chunk]:
        words = text.split()
        chunks: list[Chunk] = []
        start = 0
        pos = start_position

        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk_words = words[start:end]

            if len(chunk_words) >= self.min_chunk_size:
                chunk_text = " ".join(chunk_words)
                # Try to end on a sentence boundary
                chunk_text = self._snap_to_sentence(chunk_text)
                chunks.append(self._make_chunk(doc_id, chunk_text, pos, section_title))
                pos += 1

            # Slide with overlap
            start += self.chunk_size - self.chunk_overlap

        return chunks

    # ── Helpers ───────────────────────────────────────────────────────────
    def _snap_to_sentence(self, text: str) -> str:
        """Try to end at a sentence boundary (. ! ?) near the end."""
        if len(text) < 100:
            return text
        # Find last sentence-ending punctuation in last 20% of text
        cutoff = int(len(text) * 0.80)
        tail = text[cutoff:]
        m = list(re.finditer(r"[.!?]\s", tail))
        if m:
            last = m[-1]
            return text[:cutoff + last.end()].strip()
        return text

    def _make_chunk(self, doc_id: str, text: str,
                    position: int, section_title: Optional[str]) -> Chunk:
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            doc_id=doc_id,
            text=text.strip(),
            position=position,
            section_title=section_title,
            metadata={"word_count": len(text.split())},
        )
