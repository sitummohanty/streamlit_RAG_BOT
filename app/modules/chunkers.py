# ------------------------------------------------------------
# chunkers.py — Text and table row chunking utilities
#
# Purpose:
#   - Split long text into smaller overlapping chunks
#     (important for embeddings & RAG retrieval).
#   - Convert tabular rows into chunk-like dicts (for uniform handling).
#
# Why chunking matters:
#   - Embedding models (e.g., Gemini text-embedding-004) have context length limits.
#   - Large docs must be split into smaller windows (~500–1200 tokens).
#   - Overlap between chunks preserves context across boundaries.
#
# Used in:
#   - ingest.py: when adding PDFs, DOCX, TXT → chunk_text()
#   - tabular ingestion: rows_to_chunks() (though often rows are JSON dumps instead)
# ------------------------------------------------------------

from typing import List, Dict, Any
from .config import CHUNK_SIZE, CHUNK_OVERLAP

# ------------------------------------------------------------
# 1. Text chunker
# ------------------------------------------------------------
def chunk_text(text: str) -> List[str]:
    """
    Split a long string into overlapping chunks of fixed size.

    Args:
        text: Raw input string (possibly many pages).

    Returns:
        List of string chunks (each ≤ CHUNK_SIZE characters).

    Algorithm:
        - Sliding window with stride = CHUNK_SIZE - CHUNK_OVERLAP
        - For each step:
            - Take substring [start : start+CHUNK_SIZE]
            - Append to chunks
            - Shift start forward by (CHUNK_SIZE - CHUNK_OVERLAP)
        - Stop when end of text reached
        - Strip whitespace and drop empty chunks

    Example (CHUNK_SIZE=100, CHUNK_OVERLAP=20):
        Text: 0..199 chars
        Chunk1: 0–99
        Chunk2: 80–179
        Chunk3: 160–199
    """
    chunks = []
    n = len(text)
    start = 0

    while start < n:
        end = min(start + CHUNK_SIZE, n)
        chunks.append(text[start:end])

        if end == n:
            break  # reached end of text

        # Backtrack by CHUNK_OVERLAP to create overlap
        start = end - CHUNK_OVERLAP
        if start < 0:
            start = 0

    # Clean: strip whitespace and discard empties
    return [c.strip() for c in chunks if c.strip()]

# ------------------------------------------------------------
# 2. Tabular rows → chunk-like dicts
# ------------------------------------------------------------
def rows_to_chunks(rows: list, schema: dict) -> List[Dict[str, Any]]:
    """
    Wrap tabular rows into "chunk" dicts with schema attached.

    Args:
        rows: List of row dicts (e.g., [{"colA": "x", "colB": "y"}, ...]).
        schema: Dict describing table (columns, dtypes, etc.).

    Returns:
        List of dicts, one per row:
            {
                "row_index": int,       # index in table
                "content": str(row),    # stringified row (for embedding)
                "schema": schema        # schema info carried along
            }

    Note:
        - This provides uniformity: text chunks and table rows can both
          be represented as "chunks" with content + metadata.
        - In practice, ingest.py often stores rows directly as JSON dumps,
          but rows_to_chunks() is a reusable helper.
    """
    chunks = []
    for i, row in enumerate(rows):
        chunks.append({
            "row_index": i,
            "content": str(row),   # naive: converts dict to string
            "schema": schema
        })
    return chunks