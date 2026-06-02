# Graph RAG System

Full pipeline: Document ingestion → Knowledge Graph → Hybrid retrieval → Chat UI

## Stack
| Layer | Technology |
|---|---|
| Graph building | Qwen2.5-7B-Instruct-1M (local) |
| Answering | OpenAI GPT-4o-mini |
| NLP / NER | spaCy `en_core_web_sm` |
| Embeddings | sentence-transformers / all-MiniLM-L6-v2 |
| Vector store | ChromaDB (persistent) |
| Graph store | NetworkX (pickled) |
| API | FastAPI |
| UI | Vanilla JS (single HTML file) |

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download spaCy model
python -m spacy download en_core_web_sm

# 4. Set API key
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Run
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open http://localhost:8000 in your browser.

## Project layout

```
graph_rag/
├── main.py                   FastAPI app + all API endpoints
├── config.py                 Central config (models, paths, sizes)
├── requirements.txt
├── .env.example
│
├── ingestion/
│   ├── parsers.py            MD / CSV / PDF / TXT parsers
│   ├── chunker.py            Semantic + recursive chunking
│   └── pipeline.py           Orchestrates parse→chunk→extract→index
│
├── graph/
│   ├── extractor.py          spaCy NER + SVO relation extraction
│   └── knowledge_graph.py    NetworkX graph (nodes, edges, traversal)
│
├── storage/
│   ├── vector_store.py       ChromaDB wrapper + similarity search
│   └── doc_registry.py       JSON registry of ingested documents
│
├── query/
│   └── pipeline.py           Hybrid search (RRF) + OpenAI generation
│
├── chat/
│   └── history.py            Chat sessions + message persistence
│
├── models/
│   └── qwen_model.py         Qwen singleton loader + generate helper
│
└── static/
    └── index.html            Full chat UI (no build step needed)
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| POST | /api/documents/upload | Upload a file (multipart) |
| GET  | /api/documents | List all indexed documents |
| DELETE | /api/documents/{id} | Remove a document |
| POST | /api/sessions | Create a new chat session |
| GET  | /api/sessions | List all chat sessions |
| GET  | /api/sessions/{id} | Get session + messages |
| PATCH | /api/sessions/{id}/rename | Rename a session |
| DELETE | /api/sessions/{id} | Delete a session |
| POST | /api/query | Send a message (RAG query) |
| GET  | /api/graph/stats | Graph statistics |
| GET  | /api/graph/data | Graph nodes+edges for visualisation |
| GET  | /api/health | System health check |

## Swapping models

Everything is in `config.py`. To change:
- **NER model**: set `NLP_CONFIG["spacy_model"]` to e.g. `en_core_web_trf`
- **Answering model**: set `OPENAI_CONFIG["model"]` to any OpenAI model string
- **Embeddings**: set `EMBEDDING_CONFIG["model_name"]` to any sentence-transformers model
- **Qwen path**: update `QWEN_CONFIG["model_path"]`
