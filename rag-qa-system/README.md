# RAG-Based Document Q&A System

A production-ready Retrieval-Augmented Generation (RAG) pipeline built with **FastAPI**, **ChromaDB**, and **Docker**. Upload documents, then ask natural-language questions — the system retrieves the most relevant passages and returns a grounded answer with source attribution.

---

## Architecture

```
 ┌─────────────┐   POST /ingest    ┌──────────────┐   upsert   ┌──────────────┐
 │   Client    │ ──────────────>   │  FastAPI App  │ ─────────> │   ChromaDB   │
 │             │   POST /query     │              │  query     │  (on-disk)   │
 │             │ ──────────────>   │  Retrieval   │ <───────── │              │
 └─────────────┘                   │  + Answer    │            └──────────────┘
                                   └──────────────┘
```

**Pipeline steps:**
1. **Ingest** — extract text from `.txt`/`.md`/`.pdf`, sentence-aware chunking with configurable overlap
2. **Embed** — TF-IDF hashing embeddings (swap for `sentence-transformers` in production)
3. **Store** — cosine-indexed HNSW collection in ChromaDB with deterministic IDs (idempotent upserts)
4. **Retrieve** — semantic search, returns ranked chunks with scores
5. **Answer** — extractive answer with source attribution (plug in any LLM for generative answers)

---

## Quick Start

### Local (without Docker)

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn app.main:app --reload --port 8000

# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -F "file=@my_doc.txt"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of this document?"}'
```

### Docker

```bash
# Build and run
docker compose up --build

# Or with plain Docker
docker build -t rag-qa .
docker run -p 8000:8000 -v rag_data:/app/chroma_data rag-qa
```

---

## API Reference

### `POST /ingest`
Upload and index a document.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `file` | file | required | `.txt`, `.md`, or `.pdf` |
| `collection_name` | string | `documents` | Target collection |
| `chunk_size` | int | `512` | Max chars per chunk |
| `chunk_overlap` | int | `64` | Overlap between chunks |

**Response:**
```json
{
  "filename": "doc.txt",
  "chunks_created": 42,
  "collection": "documents",
  "message": "Successfully indexed 42 chunks"
}
```

### `POST /query`
Query the indexed documents.

```json
{
  "question": "What is retrieval-augmented generation?",
  "top_k": 5,
  "collection_name": "documents"
}
```

**Response:**
```json
{
  "question": "What is RAG?",
  "answer": "Based on the indexed documents...",
  "sources": [
    {
      "chunk_id": "abc123_chunk_0",
      "source": "doc.txt",
      "score": 0.87,
      "text_preview": "Retrieval-Augmented Generation (RAG) is..."
    }
  ],
  "retrieval_time_ms": 12.4,
  "chunks_searched": 5
}
```

### `GET /health`
Returns collection statistics and service health.

### `DELETE /collection/{name}`
Delete a collection and all its documents.

---

## Running Tests

```bash
# Run all 19 integration tests
pytest tests/ -v

# Or use the convenience script
bash scripts/run_tests.sh
```

**Test coverage:**
- API contract (status codes, response schemas)
- Ingestion accuracy (chunk counts, idempotency, format validation)
- Retrieval precision (semantic relevance, score thresholds, sub-second latency)
- End-to-end Q&A flow with source attribution

---

## Production Upgrade Path

| Component | Dev (current) | Production |
|---|---|---|
| Embeddings | TF-IDF hashing | `sentence-transformers/all-MiniLM-L6-v2` |
| Answer generation | Extractive | Claude / GPT-4 via API |
| ChromaDB | Local persistent | ChromaDB Cloud or self-hosted cluster |
| Auth | None | API key middleware |

To swap in `sentence-transformers`, replace `_get_ef()` in `app/ingestion.py`:

```python
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

def _get_ef():
    return SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
```

---

## Project Structure

```
rag-qa-system/
├── app/
│   ├── main.py          # FastAPI routes
│   ├── ingestion.py     # Text extraction, chunking, ChromaDB upsert
│   ├── retrieval.py     # Semantic search + answer generation
│   └── config.py        # Pydantic settings
├── tests/
│   └── test_api.py      # 19 integration tests
├── scripts/
│   └── run_tests.sh     # CI test runner
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
