# ------------------------------------------------------------
# vectorstore.py — Thin wrapper around ChromaDB
#
# Purpose:
#   - Abstract away ChromaDB collection handling
#   - Provide simple add/query functions for:
#       (a) text chunks (PDF/DOCX/TXT)
#       (b) table rows (CSV/JSON/XLSX)
#
#   This file is intentionally lightweight: all it does is
#   connect to Chroma and expose CRUD-style helpers.
#
# ChromaDB concepts:
#   - "Client": a connection to the database
#   - "Collection": a named set of documents/vectors
#   - Each record has: id, document (text), metadata (dict), embedding (auto)
#
# Note:
#   Chroma computes embeddings automatically if you have an embedding function
#   configured. In this repo, we wrap Gemini embeddings as the embedding function
#   when initializing the client.
# ------------------------------------------------------------

import os, json, uuid                      # Standard libraries for OS paths, JSON (unused here), UUIDs for IDs
from typing import List, Dict, Any, Optional

import chromadb                            # Main ChromaDB client library
from chromadb.config import Settings        # Config object for controlling client behavior

from .config import CHROMA_DIR              # Path to the folder where ChromaDB will persist its database

# ------------------------------------------------------------
# 1. Initialize Chroma Persistent Client
# ------------------------------------------------------------
# PersistentClient writes to disk at CHROMA_DIR, so that embeddings survive
# between runs (unlike EphemeralClient which keeps everything in memory).
#
# settings=Settings(allow_reset=False) prevents accidental wipes of collections.
# Change to True only if you want code to be able to reset collections.
# ------------------------------------------------------------
_client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=Settings(allow_reset=False)
)

# ------------------------------------------------------------
# 2. Collection retrieval
# ------------------------------------------------------------
def get_collection(name: str = "docs"):
    """
    Return an existing Chroma collection or create it if missing.
    
    Args:
        name: Name of the collection (default "docs").
              Use "docs" for unstructured text chunks,
              "tables" for tabular rows.
    
    Returns:
        A chromadb.api.types.Collection object.
    """
    return _client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}   # tells Chroma to use cosine similarity for retrieval
    )

# ------------------------------------------------------------
# 3. Add unstructured text chunks
# ------------------------------------------------------------
def add_text_chunks(
    chunks: List[str],
    metadatas: List[Dict[str, Any]],
    ids: Optional[List[str]] = None,
    collection_name: str = "docs"
):
    """
    Insert multiple text chunks into a Chroma collection.
    
    Args:
        chunks: List of text strings (each chunk = ~500 tokens typically).
        metadatas: One dict per chunk with metadata like {"source": "file.pdf", "page": 3}.
        ids: (optional) Unique IDs for each chunk. If None, UUIDs are generated.
        collection_name: Which collection to use (default "docs").
    
    Returns:
        List of IDs actually stored.
    """
    col = get_collection(collection_name)

    # If caller didn’t provide IDs, auto-generate UUIDs.
    if ids is None:
        ids = [str(uuid.uuid4()) for _ in chunks]

    # Chroma API: add(documents=..., metadatas=..., ids=...)
    # - documents: list[str]
    # - metadatas: list[dict]
    # - ids: list[str]
    col.add(documents=chunks, metadatas=metadatas, ids=ids)

    return ids

# ------------------------------------------------------------
# 4. Query unstructured text chunks
# ------------------------------------------------------------
def query_text(q: str, top_k: int = 5, collection_name: str = "docs"):
    """
    Retrieve the most similar text chunks to a query string.
    
    Args:
        q: The natural-language query string.
        top_k: How many results to return.
        collection_name: Which collection to search (default "docs").
    
    Returns:
        dict with keys like:
            {"ids": [...], "documents": [...], "metadatas": [...], "distances": [...]}
    """
    col = get_collection(collection_name)
    return col.query(query_texts=[q], n_results=top_k)

# ------------------------------------------------------------
# 5. Add structured table rows (just a thin wrapper)
# ------------------------------------------------------------
def add_table_rows(
    rows_as_text: List[str],
    metadatas: List[Dict[str, Any]],
    ids=None,
    collection_name: str = "tables"
):
    """
    Insert tabular rows into the "tables" collection.
    Each row is stored as a text string (like JSON.dumps(row)).
    
    Args:
        rows_as_text: List of row strings (e.g., '{"Employee": "Alice", "Salary": 60000}').
        metadatas: Metadata per row (often includes schema info, filename).
        ids: (optional) Row IDs. Auto-generated if None.
        collection_name: default "tables".
    
    Returns:
        List of IDs stored.
    """
    return add_text_chunks(rows_as_text, metadatas, ids, collection_name)

# ------------------------------------------------------------
# 6. Query table rows
# ------------------------------------------------------------
def query_table(q: str, top_k: int = 5, collection_name: str = "tables"):
    """
    Semantic search over ingested tabular rows.
    
    Args:
        q: The query string (e.g., "employees joined after 2021").
        top_k: How many rows to return.
        collection_name: default "tables".
    
    Returns:
        dict with ids, documents (rows_as_text), metadatas, distances.
    """
    col = get_collection(collection_name)
    return col.query(query_texts=[q], n_results=top_k)