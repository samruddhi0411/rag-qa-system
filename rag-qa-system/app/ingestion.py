"""
Document ingestion pipeline:
  raw bytes  →  text  →  chunks  →  embeddings  →  ChromaDB
"""

import hashlib
import logging
import re
from typing import Optional

import chromadb

from app.config import settings

logger = logging.getLogger(__name__)

# Singleton ChromaDB client
_client: Optional[chromadb.Client] = None


def _get_client() -> chromadb.Client:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return _client


from chromadb import EmbeddingFunction, Documents, Embeddings


class _TFIDFEmbeddingFunction(EmbeddingFunction):
    """
    Lightweight TF-IDF embedding — no network, no GPU, no downloads needed.
    Produces 512-dim float vectors via vocabulary hashing + IDF weighting.
    Swap for SentenceTransformer in production for higher semantic accuracy.
    """

    DIM = 512

    def __call__(self, input: Documents) -> Embeddings:
        import math, re, hashlib

        def tokenize(text: str) -> list[str]:
            return re.findall(r"[a-z]+", text.lower())

        N = len(input)
        token_lists = [tokenize(t) for t in input]

        # IDF over this batch
        df: dict[str, int] = {}
        for tokens in token_lists:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1

        embeddings: list[list[float]] = []
        for tokens in token_lists:
            vec = [0.0] * self.DIM
            total = len(tokens) if tokens else 1
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            for tok, count in tf.items():
                idf = math.log((N + 1) / (df.get(tok, 0) + 1)) + 1.0
                weight = (count / total) * idf
                bucket = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.DIM
                vec[bucket] += weight
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            embeddings.append([v / norm for v in vec])
        return embeddings


def _get_ef() -> _TFIDFEmbeddingFunction:
    """Return the embedding function."""
    return _TFIDFEmbeddingFunction()


def _get_collection(name: str):
    client = _get_client()
    return client.get_or_create_collection(
        name=name,
        embedding_function=_get_ef(),
        metadata={"hnsw:space": "cosine"},
    )


# ── Text extraction ────────────────────────────────────────────────────────────

def _extract_text(content: bytes, filename: str) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext in ("txt", "md"):
        return content.decode("utf-8", errors="replace")

    if ext == "pdf":
        try:
            import PyPDF2, io
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            return "\n".join(
                page.extract_text() or "" for page in reader.pages
            )
        except ImportError:
            # Fallback: treat as raw text
            return content.decode("utf-8", errors="replace")

    raise ValueError(f"Unsupported file type: {ext}")


# ── Chunking ──────────────────────────────────────────────────────────────────

def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Sentence-aware chunking:
    1. Split on sentence boundaries.
    2. Accumulate sentences until chunk_size is reached.
    3. Back-slide `overlap` chars into the next chunk.
    """
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    # Sentence-boundary split (simple but effective)
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks: list[str] = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 <= chunk_size:
            current = (current + " " + sent).strip()
        else:
            if current:
                chunks.append(current)
            # Start new chunk with overlap from previous
            overlap_text = current[-overlap:] if overlap and current else ""
            current = (overlap_text + " " + sent).strip()

    if current:
        chunks.append(current)

    return [c for c in chunks if len(c) > 20]  # drop tiny fragments


# ── Public API ─────────────────────────────────────────────────────────────────

def ingest_document(
    content: bytes,
    filename: str,
    collection_name: str = "documents",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> int:
    """
    Ingest a document: extract text → chunk → embed → store in ChromaDB.
    Returns the number of chunks created.
    """
    text = _extract_text(content, filename)
    if not text.strip():
        raise ValueError("Document appears to be empty or unreadable")

    chunks = _chunk_text(text, chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError("No usable text chunks extracted")

    collection = _get_collection(collection_name)

    # Build stable, deterministic IDs so re-ingesting the same file is idempotent
    doc_hash = hashlib.md5(content).hexdigest()[:8]
    ids = [f"{doc_hash}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": filename, "chunk_index": i, "doc_hash": doc_hash}
        for i in range(len(chunks))
    ]

    # Upsert in batches of 500 to stay well under ChromaDB limits
    batch = 500
    for start in range(0, len(chunks), batch):
        collection.upsert(
            documents=chunks[start : start + batch],
            ids=ids[start : start + batch],
            metadatas=metadatas[start : start + batch],
        )

    logger.info(f"Ingested '{filename}' → {len(chunks)} chunks into '{collection_name}'")
    return len(chunks)


def get_collection_stats() -> dict:
    try:
        client = _get_client()
        collections = client.list_collections()
        return {
            "collections": [
                {"name": c.name, "count": c.count()}
                for c in collections
            ],
            "total_chunks": sum(c.count() for c in collections),
        }
    except Exception as e:
        return {"error": str(e)}


def delete_collection(name: str) -> None:
    client = _get_client()
    client.delete_collection(name)
    logger.info(f"Deleted collection '{name}'")
