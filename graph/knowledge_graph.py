"""
graph/knowledge_graph.py — NetworkX-based property graph
"""

from __future__ import annotations
import pickle
import os
from pathlib import Path
from typing import Optional
from loguru import logger
import networkx as nx

from config import GRAPH_CONFIG
from graph.extractor import Entity, Relation


class KnowledgeGraph:
    """
    Directed property graph stored in NetworkX.
    Node types:  DOCUMENT | CHUNK | ENTITY
    Edge types:  CONTAINS | MENTIONS | RELATED_TO | SIMILAR_TO | <verb>
    """

    def __init__(self):
        self.graph: nx.DiGraph = nx.DiGraph()
        self._entity_name_map: dict[str, str] = {}  # name → node_id

    # ── Node creation ─────────────────────────────────────────────────────

    def add_document_node(self, doc_id: str, filename: str, metadata: dict):
        self.graph.add_node(doc_id, node_type="DOCUMENT",
                            label=filename, **metadata)
        logger.debug(f"Added DOCUMENT node: {doc_id}")

    def add_chunk_node(self, chunk_id: str, doc_id: str, text: str,
                       position: int, section_title: Optional[str]):
        self.graph.add_node(
            chunk_id,
            node_type="CHUNK",
            label=f"Chunk {position}",
            text=text[:200],        # store preview only
            position=position,
            section_title=section_title or "",
        )
        # DOCUMENT → CONTAINS → CHUNK
        self.graph.add_edge(doc_id, chunk_id,
                            edge_type="CONTAINS", weight=1.0)

    def add_entity_node(self, entity: Entity) -> str:
        """
        Returns the node_id used for this entity.
        Merges duplicate entity names (same name → same node).
        """
        existing = self._entity_name_map.get(entity.name.lower())
        if existing:
            # Increment mention count
            self.graph.nodes[existing]["mentions"] = (
                self.graph.nodes[existing].get("mentions", 1) + entity.mentions
            )
            return existing

        node_id = entity.entity_id
        self.graph.add_node(
            node_id,
            node_type="ENTITY",
            entity_type=entity.entity_type,
            label=entity.name,
            name=entity.name,
            mentions=entity.mentions,
            source_doc=entity.source_doc_id,
        )
        self._entity_name_map[entity.name.lower()] = node_id
        return node_id

    # ── Edge creation ─────────────────────────────────────────────────────

    def add_relations(self, relations: list[Relation],
                      entity_id_map: dict[str, str]):
        """
        entity_id_map: entity_name → node_id  (built by caller)
        """
        for rel in relations:
            from_id = entity_id_map.get(rel.from_entity.lower(), rel.from_entity)
            to_id = entity_id_map.get(rel.to_entity.lower(), rel.to_entity)

            if not self.graph.has_node(from_id) or not self.graph.has_node(to_id):
                continue  # skip dangling edges

            # Avoid duplicate edges of the same type
            if self.graph.has_edge(from_id, to_id):
                data = self.graph[from_id][to_id]
                if data.get("edge_type") == rel.relation_type:
                    data["weight"] = data.get("weight", 1.0) + 0.5
                    continue

            self.graph.add_edge(
                from_id, to_id,
                edge_type=rel.relation_type,
                source_chunk=rel.source_chunk_id,
                weight=1.0,
            )

    # ── Query helpers ─────────────────────────────────────────────────────

    def get_neighbors(self, node_id: str, hops: int = 2,
                      max_nodes: int = GRAPH_CONFIG["top_k_neighbors"]) -> list[str]:
        """BFS up to `hops` edges, return list of reachable node_ids."""
        if node_id not in self.graph:
            return []
        visited = {node_id}
        frontier = {node_id}
        for _ in range(hops):
            next_frontier = set()
            for n in frontier:
                next_frontier.update(self.graph.successors(n))
                next_frontier.update(self.graph.predecessors(n))
            frontier = next_frontier - visited
            visited.update(frontier)
            if len(visited) >= max_nodes:
                break
        visited.discard(node_id)
        return list(visited)[:max_nodes]

    def find_entity_node(self, name: str) -> Optional[str]:
        """Look up an entity node by name (case-insensitive)."""
        return self._entity_name_map.get(name.lower())

    def get_entity_chunks(self, entity_name: str) -> list[str]:
        """Return chunk_ids that MENTION this entity."""
        node_id = self.find_entity_node(entity_name)
        if not node_id:
            return []
        chunks = []
        for pred in self.graph.predecessors(node_id):
            if self.graph.nodes[pred].get("node_type") == "CHUNK":
                chunks.append(pred)
        return chunks

    def get_chunk_entities(self, chunk_id: str) -> list[dict]:
        """Return entities mentioned in a chunk."""
        entities = []
        if chunk_id not in self.graph:
            return entities
        for succ in self.graph.successors(chunk_id):
            data = self.graph.nodes[succ]
            if data.get("node_type") == "ENTITY":
                entities.append({
                    "name": data.get("name", succ),
                    "type": data.get("entity_type", ""),
                })
        return entities

    def get_node_data(self, node_id: str) -> dict:
        return dict(self.graph.nodes.get(node_id, {}))

    def stats(self) -> dict:
        nodes_by_type: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            t = data.get("node_type", "UNKNOWN")
            nodes_by_type[t] = nodes_by_type.get(t, 0) + 1
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "nodes_by_type": nodes_by_type,
        }

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str = GRAPH_CONFIG["persist_path"]):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"graph": self.graph,
                         "name_map": self._entity_name_map}, f)
        logger.info(f"Graph saved → {path}  ({self.stats()})")

    def load(self, path: str = GRAPH_CONFIG["persist_path"]) -> bool:
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.graph = data["graph"]
        self._entity_name_map = data["name_map"]
        logger.info(f"Graph loaded ← {path}  ({self.stats()})")
        return True
