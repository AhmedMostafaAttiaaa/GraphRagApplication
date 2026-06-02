"""
config.py — Central configuration for Graph RAG system
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── LLM: Qwen (graph / entity extraction) ────────────────────────────────
QWEN_CONFIG = {
    "model_path": "/root/leads/qwen_cache_directory/models--Qwen--Qwen2.5-7B-Instruct-1M/snapshots/e28526f7bb80e2a9c8af03b831a9af3812f18fba",
    "tokenizer_name": "Qwen/Qwen2.5-7B-Instruct-1M",
    "max_new_tokens": 1024,
    "temperature": 0.1,
}

# ─── LLM: OpenAI (answering) ──────────────────────────────────────────────
OPENAI_CONFIG = {
    "api_key": os.getenv("OPENAI_API_KEY", ""),
    "model": "gpt-4o-mini",
    "max_tokens": 2048,
    "temperature": 0.2,
}

# ─── Embeddings ───────────────────────────────────────────────────────────
EMBEDDING_CONFIG = {
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    "dimension": 384,
}

# ─── NLP / NER ────────────────────────────────────────────────────────────
NLP_CONFIG = {
    "spacy_model": "en_core_web_sm",   # swap to en_core_web_trf for accuracy
}

# ─── ChromaDB ─────────────────────────────────────────────────────────────
CHROMA_CONFIG = {
    "persist_directory": "./data/chroma_db",
    "collection_name": "graph_rag_chunks",
}

# ─── Chunking ─────────────────────────────────────────────────────────────
CHUNK_CONFIG = {
    "chunk_size": 512,       # tokens
    "chunk_overlap": 64,     # tokens
    "min_chunk_size": 50,
}

# ─── Graph ────────────────────────────────────────────────────────────────
GRAPH_CONFIG = {
    "persist_path": "./data/graph.pkl",
    "max_hops": 3,
    "top_k_neighbors": 10,
}

# ─── Query ────────────────────────────────────────────────────────────────
QUERY_CONFIG = {
    "vector_top_k": 10,
    "graph_top_k": 10,
    "final_top_k": 6,
    "context_window_messages": 10,
}

# ─── File Upload ──────────────────────────────────────────────────────────
UPLOAD_CONFIG = {
    "upload_dir": "./data/uploads",
    "max_file_size_mb": 50,
    "allowed_types": [".md", ".csv", ".pdf", ".txt"],
}
