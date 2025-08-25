# ------------------------------------------------------------
# rag_text.py — Retrieval-Augmented Generation over text documents
#
# Purpose:
#   - Retrieve semantically similar text chunks from Chroma ("docs" collection)
#   - Build a context-aware prompt for Gemini including those chunks
#   - Ask Gemini to generate a grounded answer using only that context
#
# Flow:
#   1) User asks a question about ingested docs.
#   2) retrieve(): query Chroma for top-k chunks (docs collection).
#   3) build_prompt(): create an instruction prompt with context chunks.
#   4) answer(): run Gemini → return final grounded answer.
# ------------------------------------------------------------

from typing import List, Dict, Any
import google.generativeai as genai       # Gemini SDK

from .config import GOOGLE_API_KEY, GEN_MODEL, TOP_K
from .vectorstore import query_text       # our wrapper for Chroma "docs" collection

# ------------------------------------------------------------
# 1. Configure Gemini client if API key is available
# ------------------------------------------------------------
if GOOGLE_API_KEY:
    # Sets the global API key for the Gemini SDK.
    genai.configure(api_key=GOOGLE_API_KEY)

# ------------------------------------------------------------
# 2. Retrieve relevant chunks from Chroma ("docs" collection)
# ------------------------------------------------------------
def retrieve(query: str, top_k: int = TOP_K):
    """
    Retrieve top-k text chunks from Chroma relevant to the query.

    Args:
        query: User's natural-language question.
        top_k: Number of chunks to fetch (default from config).

    Returns:
        docs: List of dicts like:
            [
                {
                    "content": "chunk of text...",
                    "meta": {"source": "report.pdf", "page": 2, "doc_id": "..."}
                },
                ...
            ]
    """
    # Run a similarity search on the "docs" collection.
    res = query_text(query, top_k=top_k, collection_name="docs")
    # res has structure:
    # {
    #   "documents": [["chunk1", "chunk2", ...]],
    #   "metadatas": [[{...}, {...}, ...]],
    #   "distances": [[...]],
    #   "ids": [[...]]
    # }

    docs = []
    # Iterate over the first list of documents + their metadata.
    for doc, meta in zip(res.get("documents", [[]])[0], res.get("metadatas", [[]])[0]):
        docs.append({"content": doc, "meta": meta})

    return docs

# ------------------------------------------------------------
# 3. Build RAG prompt for Gemini
# ------------------------------------------------------------
def build_prompt(query: str, contexts: List[Dict[str, Any]]) -> str:
    """
    Construct a Gemini prompt including the retrieved context chunks.

    Args:
        query: User's natural-language question.
        contexts: List of {"content": text, "meta": {...}} dicts.

    Returns:
        A string prompt instructing Gemini to answer only from the context.
    """
    parts = []
    for c in contexts:
        src = c["meta"].get("source", "?")    # e.g., filename like "report.pdf"
        content = c["content"]                # the actual text chunk
        parts.append(f"[Source: {src}]\n{content}")

    # Join all chunks with spacing between them.
    ctx_text = "\n\n".join(parts)

    # The instruction forces Gemini to ONLY use provided context,
    # and to say "I don't know" if the answer isn’t there.
    prompt = (
        "You are a helpful assistant. Answer based **only** on the provided context. "
        "If not present in context, say you don't know.\n\n"
        f"Question: {query}\n\n"
        f"Context:\n{ctx_text}\n\n"
        "Answer with citations in the form (source)."
    )
    return prompt

# ------------------------------------------------------------
# 4. Generate final answer using Gemini
# ------------------------------------------------------------
def answer(query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY not set.")

    # Create Gemini model with deterministic config
    model = genai.GenerativeModel(
        GEN_MODEL,
        generation_config={
            "temperature": 0.0,
            "top_p": 0.0,
            "top_k": 1,
            "max_output_tokens": 512,
        }
    )

    # Build RAG prompt
    prompt = build_prompt(query, contexts)

    # Generate grounded answer
    out = model.generate_content(prompt)

    return {"answer": out.text, "contexts": contexts}