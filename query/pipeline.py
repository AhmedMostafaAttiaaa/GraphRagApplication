"""
query/pipeline.py — Hybrid retrieval (vector + graph) + OpenAI answer generation
"""

from __future__ import annotations
from loguru import logger
from openai import OpenAI

from config import OPENAI_CONFIG, QUERY_CONFIG
from storage.vector_store import VectorStore
from graph.knowledge_graph import KnowledgeGraph
from storage.doc_registry import DocRegistry


# ── OpenAI client (lazy) ─────────────────────────────────────────────────
_openai_client: OpenAI | None = None

def _get_openai() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=OPENAI_CONFIG["api_key"])
    return _openai_client


class QueryPipeline:
    def __init__(self, graph: KnowledgeGraph, vector_store: VectorStore,
                 registry: DocRegistry):
        self.graph = graph
        self.vector_store = vector_store
        self.registry = registry

    # ── Main entry point ──────────────────────────────────────────────────

    def query(self, user_query: str,
              chat_history: list[dict] | None = None) -> dict:
        """
        Returns:
          {
            "answer": str,
            "sources": [{"chunk_id", "doc_id", "filename", "text", "score"}],
            "graph_entities": [{"name", "type"}],
            "graph_path": [str],
          }
        """
        chat_history = chat_history or []

        # ── 1. Vector search ──────────────────────────────────────────
        vector_hits = self.vector_store.search(
            query=user_query,
            top_k=QUERY_CONFIG["vector_top_k"],
        )
        logger.debug(f"Vector hits: {len(vector_hits)}")

        # ── 2. Graph traversal ────────────────────────────────────────
        graph_hits = self._graph_search(user_query, vector_hits)
        logger.debug(f"Graph hits: {len(graph_hits)}")

        # ── 3. Merge & re-rank (RRF) ──────────────────────────────────
        merged = self._rrf_merge(vector_hits, graph_hits,
                                 k=QUERY_CONFIG["final_top_k"])

        # ── 4. Enrich with filenames ──────────────────────────────────
        all_docs = {d["doc_id"]: d["filename"]
                    for d in self.registry.all()}
        for hit in merged:
            hit["filename"] = all_docs.get(hit["doc_id"], "unknown")

        # ── 5. Collect graph entities from top chunks ─────────────────
        graph_entities: list[dict] = []
        graph_path: list[str] = []
        seen_ents: set[str] = set()
        for hit in merged[:4]:
            for ent in self.graph.get_chunk_entities(hit["chunk_id"]):
                if ent["name"] not in seen_ents:
                    graph_entities.append(ent)
                    graph_path.append(ent["name"])
                    seen_ents.add(ent["name"])

        # ── 6. Build context string ───────────────────────────────────
        context = self._build_context(merged)

        # ── 7. Call OpenAI ────────────────────────────────────────────
        answer = self._generate_answer(
            user_query=user_query,
            context=context,
            chat_history=chat_history,
        )

        return {
            "answer": answer,
            "sources": merged,
            "graph_entities": graph_entities,
            "graph_path": graph_path,
        }

    # ── Graph search ──────────────────────────────────────────────────────

    def _graph_search(self, query: str,
                      vector_hits: list[dict]) -> list[dict]:
        """
        1. Find entity nodes matching query tokens.
        2. Expand neighbours (multi-hop).
        3. Collect chunk nodes from the neighbourhood.
        """
        hits = []
        seen_chunks: set[str] = set()

        # Seed: chunks already found by vector search
        seed_chunk_ids = [h["chunk_id"] for h in vector_hits[:5]]

        # Expand each seed chunk's entity neighbourhood
        for chunk_id in seed_chunk_ids:
            neighbour_ids = self.graph.get_neighbors(
                chunk_id,
                hops=GRAPH_CONFIG_HOPS,
                max_nodes=20,
            )
            for nid in neighbour_ids:
                ndata = self.graph.get_node_data(nid)
                if ndata.get("node_type") == "CHUNK" and nid not in seen_chunks:
                    chunk = self.vector_store.get_chunk_by_id(nid)
                    if chunk:
                        hits.append({
                            "chunk_id": nid,
                            "doc_id": chunk["metadata"]["doc_id"],
                            "text": chunk["text"],
                            "score": 0.5,   # graph hits get a base score
                            "section_title": chunk["metadata"].get("section_title", ""),
                        })
                        seen_chunks.add(nid)

        return hits

    # ── RRF merge ─────────────────────────────────────────────────────────

    @staticmethod
    def _rrf_merge(vector_hits: list[dict], graph_hits: list[dict],
                   k: int = 60) -> list[dict]:
        """Reciprocal Rank Fusion of two ranked lists."""
        scores: dict[str, float] = {}
        data: dict[str, dict] = {}

        for rank, hit in enumerate(vector_hits):
            cid = hit["chunk_id"]
            scores[cid] = scores.get(cid, 0) + 1.0 / (rank + k)
            data[cid] = hit

        for rank, hit in enumerate(graph_hits):
            cid = hit["chunk_id"]
            scores[cid] = scores.get(cid, 0) + 1.0 / (rank + k)
            if cid not in data:
                data[cid] = hit

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        result = []
        for cid, score in ranked[:QUERY_CONFIG["final_top_k"]]:
            entry = dict(data[cid])
            entry["rrf_score"] = round(score, 6)
            result.append(entry)
        return result

    # ── Context builder ───────────────────────────────────────────────────

    @staticmethod
    def _build_context(hits: list[dict]) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            title = h.get("section_title") or h.get("filename", "")
            parts.append(
                f"[{i}] Source: {h.get('filename','?')} / {title}\n{h['text']}"
            )
        return "\n\n---\n\n".join(parts)

    # ── OpenAI generation ─────────────────────────────────────────────────

    def _generate_answer(self, user_query: str, context: str,
                         chat_history: list[dict]) -> str:
        system_prompt = (
            "You are a knowledgeable assistant with access to a document knowledge base.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain enough information, say so clearly.\n"
            "Be concise, accurate, and cite the source numbers [1], [2], etc. when useful.\n"
        )

        messages = [{"role": "system", "content": system_prompt}]

        # Add sliding chat history
        for msg in chat_history[-(QUERY_CONFIG["context_window_messages"]):]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Current turn
        messages.append({
            "role": "user",
            "content": (
                f"Context:\n{context}\n\n"
                f"Question: {user_query}"
            ),
        })

        client = _get_openai()
        response = client.chat.completions.create(
            model=OPENAI_CONFIG["model"],
            messages=messages,
            max_tokens=OPENAI_CONFIG["max_tokens"],
            temperature=OPENAI_CONFIG["temperature"],
        )
        return response.choices[0].message.content.strip()


# Module-level constant used in _graph_search
from config import GRAPH_CONFIG
GRAPH_CONFIG_HOPS = GRAPH_CONFIG["max_hops"]
