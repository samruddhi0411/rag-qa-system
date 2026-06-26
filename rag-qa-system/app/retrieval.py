"""
Retrieval layer:
  question  →  embed  →  ChromaDB cosine search  →  ranked chunks
  chunks + question  →  LLM prompt  →  answer
"""

import logging
from typing import Optional

from app.ingestion import _get_collection

logger = logging.getLogger(__name__)


# ── Retrieval ──────────────────────────────────────────────────────────────────

def retrieve_chunks(
    question: str,
    collection_name: str = "documents",
    top_k: int = 5,
) -> list[dict]:
    """
    Semantic search over ChromaDB.
    Returns a list of dicts: {id, text, metadata, score}.
    """
    collection = _get_collection(collection_name)

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for idx, (doc, meta, dist) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ):
        # ChromaDB cosine distance → similarity score (1 = identical)
        score = 1.0 - dist
        chunks.append(
            {
                "id": results["ids"][0][idx],
                "text": doc,
                "metadata": meta,
                "score": score,
            }
        )

    # Sort by descending similarity
    chunks.sort(key=lambda c: c["score"], reverse=True)
    logger.debug(f"Retrieved {len(chunks)} chunks for: '{question[:60]}'")
    return chunks


# ── Answer generation ──────────────────────────────────────────────────────────

def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["metadata"].get("source", "unknown")
        parts.append(f"[{i}] (from {source}, score={chunk['score']:.3f})\n{chunk['text']}")
    return "\n\n".join(parts)


def answer_question(question: str, chunks: list[dict]) -> str:
    """
    Generate an answer from retrieved chunks.
    Uses a lightweight extractive approach so no LLM key is required.
    Swap _extractive_answer() for _llm_answer() when an API key is available.
    """
    return _extractive_answer(question, chunks)


def _extractive_answer(question: str, chunks: list[dict]) -> str:
    """
    Rank-and-extract answer: returns the most relevant passage with light
    summarisation.  No external API needed – suitable for demo / CI.
    """
    if not chunks:
        return "No relevant information found in the indexed documents."

    # Use the highest-scoring chunk as the primary answer source
    best = chunks[0]
    source = best["metadata"].get("source", "unknown")
    score = best["score"]

    # Additional context snippets from remaining chunks
    extra_sources = list({c["metadata"].get("source", "unknown") for c in chunks[1:]})

    answer = (
        f"Based on the indexed documents, here is the most relevant passage "
        f"(from '{source}', relevance {score:.2f}):\n\n"
        f"{best['text']}"
    )

    if extra_sources:
        answer += f"\n\nAdditional context was found in: {', '.join(extra_sources[:3])}."

    return answer


def _llm_answer(question: str, chunks: list[dict], api_key: str) -> str:
    """
    Optional: swap in when you have an OpenAI / Anthropic key.
    Kept here as a reference implementation.
    """
    import anthropic  # or openai

    context = _build_context(chunks)
    prompt = (
        f"Answer the question using ONLY the context below. "
        f"If the context doesn't contain the answer, say so.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\nANSWER:"
    )

    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text
