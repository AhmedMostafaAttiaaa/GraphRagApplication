"""
ingestion/pipeline.py — Orchestrates parse → chunk → extract → index
"""

from __future__ import annotations
import uuid
from pathlib import Path
from loguru import logger

from ingestion.parsers import DocumentParser
from ingestion.chunker import Chunker
from graph.extractor import EntityExtractor
from graph.knowledge_graph import KnowledgeGraph
from storage.vector_store import VectorStore
from storage.doc_registry import DocRegistry


class IngestionPipeline:
    def __init__(self):
        self.parser = DocumentParser()
        self.chunker = Chunker()
        self.extractor = EntityExtractor()
        self.graph = KnowledgeGraph()
        self.vector_store = VectorStore()
        self.registry = DocRegistry()

        # Try to load persisted graph
        self.graph.load()

    # ── Public ────────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> dict:
        """
        Full pipeline for one file.
        Returns summary dict.
        """
        path = Path(file_path)
        doc_id = str(uuid.uuid4())

        logger.info(f"▶ Ingesting {path.name}  (id={doc_id})")

        # ── 1. Parse ──────────────────────────────────────────────────
        parsed = self.parser.parse(file_path, doc_id)

        # ── 2. Add document node to graph ─────────────────────────────
        self.graph.add_document_node(
            doc_id=doc_id,
            filename=parsed.filename,
            metadata=parsed.metadata,
        )

        # ── 3. Chunk ──────────────────────────────────────────────────
        chunks = self.chunker.chunk_document(
            doc_id=doc_id,
            sections=parsed.sections,
            full_text=parsed.content,
        )
        logger.info(f"  → {len(chunks)} chunks")

        # ── 4. Add chunk nodes + extract entities ─────────────────────
        all_entities = []
        all_relations = []
        entity_id_map: dict[str, str] = {}   # lower-name → graph node_id

        for chunk in chunks:
            self.graph.add_chunk_node(
                chunk_id=chunk.chunk_id,
                doc_id=doc_id,
                text=chunk.text,
                position=chunk.position,
                section_title=chunk.section_title,
            )

            entities, relations = self.extractor.extract(
                text=chunk.text,
                chunk_id=chunk.chunk_id,
                doc_id=doc_id,
            )

            # Add entity nodes, build name→id map
            for ent in entities:
                node_id = self.graph.add_entity_node(ent)
                entity_id_map[ent.name.lower()] = node_id

            all_entities.extend(entities)
            all_relations.extend(relations)

        # ── 5. Add all relations to graph ─────────────────────────────
        self.graph.add_relations(all_relations, entity_id_map)

        # ── 6. Index chunks in ChromaDB ───────────────────────────────
        chunk_dicts = [c.to_dict() for c in chunks]
        self.vector_store.add_chunks(chunk_dicts)

        # ── 7. Persist graph ──────────────────────────────────────────
        self.graph.save()

        # ── 8. Register document ──────────────────────────────────────
        self.registry.add(
            doc_id=doc_id,
            filename=parsed.filename,
            file_type=parsed.file_type,
            chunk_count=len(chunks),
            metadata=parsed.metadata,
        )

        stats = self.graph.stats()
        summary = {
            "doc_id": doc_id,
            "filename": parsed.filename,
            "chunks": len(chunks),
            "entities": len(set(e.name for e in all_entities)),
            "relations": len(all_relations),
            "graph_nodes": stats["total_nodes"],
            "graph_edges": stats["total_edges"],
        }
        logger.info(f"✓ Ingestion complete: {summary}")
        return summary
