"""
graph/extractor.py — Entity & relation extraction using spaCy
Qwen is used for deeper relation extraction on important chunks.
"""

from __future__ import annotations
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

try:
    import spacy
    _NLP = None   # lazy-loaded
except ImportError:
    spacy = None  # type: ignore
    _NLP = None

from config import NLP_CONFIG


# ─── Data models ─────────────────────────────────────────────────────────

@dataclass
class Entity:
    entity_id: str
    name: str
    entity_type: str        # PERSON, ORG, PRODUCT, LOCATION, DATE, CONCEPT, …
    source_doc_id: str
    mentions: int = 1
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "name": self.name,
            "entity_type": self.entity_type,
            "source_doc_id": self.source_doc_id,
            "mentions": self.mentions,
        }


@dataclass
class Relation:
    relation_id: str
    from_entity: str        # entity name (or chunk_id)
    to_entity: str
    relation_type: str      # MENTIONS, RELATED_TO, PART_OF, WORKS_FOR, …
    source_chunk_id: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "relation_id": self.relation_id,
            "from": self.from_entity,
            "to": self.to_entity,
            "type": self.relation_type,
            "source_chunk": self.source_chunk_id,
        }


# ─── spaCy NER ────────────────────────────────────────────────────────────

def _get_nlp():
    global _NLP
    if _NLP is None:
        if spacy is None:
            raise RuntimeError("spaCy not installed.")
        model = NLP_CONFIG["spacy_model"]
        try:
            _NLP = spacy.load(model)
        except OSError:
            logger.warning(f"spaCy model '{model}' not found; downloading…")
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "spacy", "download", model], check=True)
            _NLP = spacy.load(model)
    return _NLP


# ─── Main Extractor ──────────────────────────────────────────────────────

class EntityExtractor:
    """
    Extracts entities and relations from a chunk of text.
    - NER: spaCy (fast, offline)
    - Relation extraction: rule-based + optional Qwen for richer graphs
    """

    # spaCy entity types we care about
    KEEP_TYPES = {
        "PERSON", "ORG", "PRODUCT", "GPE", "LOC",
        "DATE", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
        "NORP",   # nationalities / political groups
    }

    # Normalised type map (spaCy → our labels)
    TYPE_MAP = {
        "PERSON": "PERSON",
        "ORG": "ORGANIZATION",
        "PRODUCT": "PRODUCT",
        "GPE": "LOCATION",
        "LOC": "LOCATION",
        "DATE": "DATE",
        "EVENT": "EVENT",
        "WORK_OF_ART": "WORK",
        "LAW": "LAW",
        "LANGUAGE": "LANGUAGE",
        "NORP": "GROUP",
    }

    def extract(self, text: str, chunk_id: str,
                doc_id: str) -> tuple[list[Entity], list[Relation]]:
        nlp = _get_nlp()
        doc = nlp(text[:100_000])   # safety limit

        # ── 1. Named entities ──────────────────────────────────────────
        seen_names: dict[str, Entity] = {}

        for ent in doc.ents:
            if ent.label_ not in self.KEEP_TYPES:
                continue
            name = self._normalise_name(ent.text)
            if not name or len(name) < 2:
                continue

            etype = self.TYPE_MAP.get(ent.label_, ent.label_)

            if name in seen_names:
                seen_names[name].mentions += 1
            else:
                seen_names[name] = Entity(
                    entity_id=str(uuid.uuid4()),
                    name=name,
                    entity_type=etype,
                    source_doc_id=doc_id,
                )

        entities = list(seen_names.values())

        # ── 2. Relations ───────────────────────────────────────────────
        relations: list[Relation] = []

        # 2a. chunk MENTIONS each entity
        for ent in entities:
            relations.append(Relation(
                relation_id=str(uuid.uuid4()),
                from_entity=chunk_id,
                to_entity=ent.name,
                relation_type="MENTIONS",
                source_chunk_id=chunk_id,
            ))

        # 2b. co-occurrence: entities in the same sentence are RELATED_TO
        for sent in doc.sents:
            sent_ents = [
                self._normalise_name(e.text)
                for e in sent.ents
                if e.label_ in self.KEEP_TYPES and
                   len(self._normalise_name(e.text)) >= 2
            ]
            sent_ents = list(dict.fromkeys(sent_ents))  # dedup, preserve order
            for i in range(len(sent_ents)):
                for j in range(i + 1, len(sent_ents)):
                    relations.append(Relation(
                        relation_id=str(uuid.uuid4()),
                        from_entity=sent_ents[i],
                        to_entity=sent_ents[j],
                        relation_type="RELATED_TO",
                        source_chunk_id=chunk_id,
                    ))

        # 2c. Dependency-based: subject–verb–object triples
        relations.extend(self._extract_svo(doc, chunk_id))

        logger.debug(
            f"Chunk {chunk_id[:8]}: {len(entities)} entities, "
            f"{len(relations)} relations"
        )
        return entities, relations

    # ── SVO extraction ────────────────────────────────────────────────────
    def _extract_svo(self, doc, chunk_id: str) -> list[Relation]:
        relations = []
        for token in doc:
            if token.dep_ == "nsubj" and token.head.pos_ == "VERB":
                subj = token.text.strip()
                verb = token.head.lemma_.upper()
                # Look for direct objects
                for child in token.head.children:
                    if child.dep_ in ("dobj", "attr", "pobj"):
                        obj = child.text.strip()
                        if subj and obj and len(subj) > 1 and len(obj) > 1:
                            relations.append(Relation(
                                relation_id=str(uuid.uuid4()),
                                from_entity=subj,
                                to_entity=obj,
                                relation_type=verb,
                                source_chunk_id=chunk_id,
                                metadata={"extraction": "svo"},
                            ))
        return relations

    # ── Utils ─────────────────────────────────────────────────────────────
    @staticmethod
    def _normalise_name(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"[\"'(){}\[\]]", "", text)
        return text.strip()
