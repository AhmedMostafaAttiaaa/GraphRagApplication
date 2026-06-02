"""
storage/vector_store.py — ChromaDB + sentence-transformers embedding store
"""

from __future__ import annotations
import os
from typing import Optional
from loguru import logger

from config import CHROMA_CONFIG, EMBEDDING_CONFIG


class VectorStore:
    """
    Wraps ChromaDB with a sentence-transformers embedding function.
    Stores chunk texts + metadata, supports similarity search.
    """

    def __init__(self):
        self._client = None
        self._collection = None
        self._embedding_fn = None

    # ── Lazy init ─────────────────────────────────────────────────────────
    def _init(self):
        if self._collection is not None:
            return

        import chromadb
        from chromadb.utils import embedding_functions

        persist_dir = CHROMA_CONFIG["persist_directory"]
        os.makedirs(persist_dir, exist_ok=True)

        self._client = chromadb.PersistentClient(path=persist_dir)

        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_CONFIG["model_name"]
        )

        self._collection = self._client.get_or_create_collection(
            name=CHROMA_CONFIG["collection_name"],
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB ready — collection '{CHROMA_CONFIG['collection_name']}' "
            f"({self._collection.count()} docs)"
        )

    # ── Add chunks ────────────────────────────────────────────────────────
    def add_chunks(self, chunks: list[dict]):
        """
        chunks: list of {chunk_id, doc_id, text, position, section_title, metadata}
        """
        self._init()

        ids, texts, metadatas = [], [], []
        for c in chunks:
            ids.append(c["chunk_id"])
            texts.append(c["text"])
            metadatas.append({
                "doc_id": c["doc_id"],
                "position": c["position"],
                "section_title": c.get("section_title") or "",
                "word_count": c.get("metadata", {}).get("word_count", 0),
            })

        # ChromaDB upsert to avoid duplicate errors on re-index
        self._collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
        logger.debug(f"Upserted {len(ids)} chunks to vector store")

    # ── Search ────────────────────────────────────────────────────────────
    def search(self, query: str, top_k: int = 10,
               doc_filter: Optional[list[str]] = None) -> list[dict]:
        """
        Returns list of {chunk_id, doc_id, text, score, section_title}
        """
        self._init()

        where = None
        if doc_filter:
            where = {"doc_id": {"$in": doc_filter}}

        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, max(1, self._collection.count())),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for i, chunk_id in enumerate(results["ids"][0]):
            distance = results["distances"][0][i]
            score = 1.0 - distance          # cosine distance → similarity
            hits.append({
                "chunk_id": chunk_id,
                "doc_id": results["metadatas"][0][i]["doc_id"],
                "text": results["documents"][0][i],
                "score": round(score, 4),
                "section_title": results["metadatas"][0][i].get("section_title", ""),
            })

        return hits

    # ── Utils ─────────────────────────────────────────────────────────────
    def get_chunk_by_id(self, chunk_id: str) -> Optional[dict]:
        self._init()
        try:
            result = self._collection.get(
                ids=[chunk_id], include=["documents", "metadatas"]
            )
            if result["ids"]:
                return {
                    "chunk_id": chunk_id,
                    "text": result["documents"][0],
                    "metadata": result["metadatas"][0],
                }
        except Exception:
            pass
        return None

    def count(self) -> int:
        self._init()
        return self._collection.count()

    def delete_doc(self, doc_id: str):
        self._init()
        self._collection.delete(where={"doc_id": doc_id})
        logger.info(f"Deleted chunks for doc {doc_id}")
