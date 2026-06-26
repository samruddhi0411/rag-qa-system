"""
RAG-Based Document Q&A System
FastAPI + ChromaDB pipeline with sub-second retrieval
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import time
import logging

from app.ingestion import ingest_document, get_collection_stats
from app.retrieval import retrieve_chunks, answer_question
from app.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document Q&A System",
    description="Retrieval-Augmented Generation pipeline for document question answering",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response Models ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    collection_name: str = "documents"


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict]
    retrieval_time_ms: float
    chunks_searched: int


class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    collection: str
    message: str


class HealthResponse(BaseModel):
    status: str
    collection_stats: dict


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    stats = get_collection_stats()
    return HealthResponse(status="healthy", collection_stats=stats)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(...),
    collection_name: str = "documents",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
):
    """Upload and index a document into the vector store."""
    if not file.filename.endswith((".txt", ".pdf", ".md")):
        raise HTTPException(
            status_code=400,
            detail="Only .txt, .pdf, and .md files are supported",
        )

    content = await file.read()
    try:
        chunks_created = ingest_document(
            content=content,
            filename=file.filename,
            collection_name=collection_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception as e:
        logger.error(f"Ingestion failed for {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return IngestResponse(
        filename=file.filename,
        chunks_created=chunks_created,
        collection=collection_name,
        message=f"Successfully indexed {chunks_created} chunks",
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Query the document collection and return an answer with sources."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    t0 = time.perf_counter()
    chunks = retrieve_chunks(
        question=request.question,
        collection_name=request.collection_name,
        top_k=request.top_k,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found. Please ingest documents first.",
        )

    answer = answer_question(question=request.question, chunks=chunks)

    sources = [
        {
            "chunk_id": c["id"],
            "source": c["metadata"].get("source", "unknown"),
            "score": round(c["score"], 4),
            "text_preview": c["text"][:200] + "..." if len(c["text"]) > 200 else c["text"],
        }
        for c in chunks
    ]

    logger.info(
        f"Query answered in {retrieval_ms:.1f}ms | {len(chunks)} chunks | '{request.question[:60]}'"
    )

    return QueryResponse(
        question=request.question,
        answer=answer,
        sources=sources,
        retrieval_time_ms=round(retrieval_ms, 2),
        chunks_searched=len(chunks),
    )


@app.delete("/collection/{collection_name}")
async def delete_collection(collection_name: str):
    """Delete a collection and all its documents."""
    from app.ingestion import delete_collection as _del
    _del(collection_name)
    return {"message": f"Collection '{collection_name}' deleted"}
