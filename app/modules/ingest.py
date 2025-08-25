# ------------------------------------------------------------
# ingest.py — File ingestion pipeline
#
# Purpose:
#   - Save uploaded file to disk (data/)
#   - Detect MIME type
#   - Depending on type:
#       * Text docs (PDF, DOCX, TXT) → extract text → chunk → embed → add to "docs" collection
#       * Tables (CSV, JSON, XLSX) → load into DataFrame(s) → row-wise JSON → embed → add to "tables" collection
#       * Others → mark as "binary" unsupported
#   - Add metadata entry into doc_store.json for every file
#   - Return stats to display in UI
#
# This module glues together:
#   - utils.py (doc_store functions, MIME detection)
#   - extractors.py (text/table extractors)
#   - chunkers.py (chunk text intelligently for RAG)
#   - vectorstore.py (ChromaDB add_* functions)
# ------------------------------------------------------------

import os, io, json
from typing import List, Dict, Any

from .config import DATA_DIR
from .utils import add_doc_record, guess_mime

# Extractors: specific loaders for each format
from .extractors import (
    extract_text_pdf,      # returns (text, pages)
    extract_text_docx,     # returns text
    extract_text_txt,      # returns text
    load_table_csv,        # returns DataFrame
    load_table_json,       # returns DataFrame
    load_table_xlsx        # returns dict[sheet_name] = DataFrame
)

# Chunker for text-based docs
from .chunkers import chunk_text

# Chroma vector store writers
from .vectorstore import add_text_chunks, add_table_rows

# ------------------------------------------------------------
# 1. Save raw file to disk
# ------------------------------------------------------------
def save_file(file_name: str, data: bytes) -> str:
    """
    Save uploaded bytes to disk under DATA_DIR.
    
    Args:
        file_name: Original filename (string).
        data: Raw file bytes (from Streamlit uploader).
    
    Returns:
        path: Filesystem path where file was saved.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, file_name)
    with open(path, "wb") as f:
        f.write(data)
    return path

# ------------------------------------------------------------
# 2. Main ingestion entry-point
# ------------------------------------------------------------
def ingest_file(file_name: str, data: bytes) -> Dict[str, Any]:
    """
    Ingest a file into the system:
      - Save to disk
      - Detect MIME type
      - Extract content (text or table rows)
      - Chunk text or rowify table
      - Add embeddings to Chroma
      - Record metadata in doc_store.json
    
    Args:
        file_name: Original filename (string).
        data: Raw bytes.
    
    Returns:
        Dict with stats about ingestion (chunks, rows, pages, etc.).
    """
    # Detect MIME type (based on extension)
    mime = guess_mime(file_name)

    # Save raw file to disk
    path = save_file(file_name, data)

    # File size in bytes
    size = len(data)

    # --------------------------------------------------------
    # Case A: PDF
    # --------------------------------------------------------
    if mime == "application/pdf":
        text, pages = extract_text_pdf(data)   # returns (full_text, num_pages)
        # Add metadata record to doc_store.json
        doc_id = add_doc_record(file_name, "pdf", path, size, pages=pages)
        # Split text into manageable RAG chunks
        chunks = chunk_text(text)
        # Build metadata per chunk
        metas = [{"source": file_name, "doc_id": doc_id, "type": "text"} for _ in chunks]
        # Add chunks to Chroma "docs" collection
        add_text_chunks(chunks, metas, collection_name="docs")
        return {"doc_id": doc_id, "pages": pages, "chunks": len(chunks)}

    # --------------------------------------------------------
    # Case B: DOCX (Word)
    # --------------------------------------------------------
    elif mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        text = extract_text_docx(data)
        doc_id = add_doc_record(file_name, "docx", path, size)
        chunks = chunk_text(text)
        metas = [{"source": file_name, "doc_id": doc_id, "type": "text"} for _ in chunks]
        add_text_chunks(chunks, metas, collection_name="docs")
        return {"doc_id": doc_id, "chunks": len(chunks)}

    # --------------------------------------------------------
    # Case C: Plain text
    # --------------------------------------------------------
    elif mime == "text/plain":
        text = extract_text_txt(data)
        doc_id = add_doc_record(file_name, "txt", path, size)
        chunks = chunk_text(text)
        metas = [{"source": file_name, "doc_id": doc_id, "type": "text"} for _ in chunks]
        add_text_chunks(chunks, metas, collection_name="docs")
        return {"doc_id": doc_id, "chunks": len(chunks)}

    # --------------------------------------------------------
    # Case D: CSV
    # --------------------------------------------------------
    elif mime == "text/csv":
        df = load_table_csv(data)
        # Schema preview: column names, dtypes, row count
        schema = {
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "rows": len(df)
        }
        doc_id = add_doc_record(file_name, "csv", path, size, schema=schema)
        # Convert rows to JSON strings
        rows_text = df.astype(str).to_dict(orient="records")
        rows_text = [json.dumps(r, ensure_ascii=False) for r in rows_text]
        metas = [{"source": file_name, "doc_id": doc_id, "type": "table"} for _ in rows_text]
        add_table_rows(rows_text, metas, collection_name="tables")
        return {"doc_id": doc_id, "rows": len(rows_text)}

    # --------------------------------------------------------
    # Case E: JSON (structured array of records)
    # --------------------------------------------------------
    elif mime == "application/json":
        df = load_table_json(data)
        schema = {
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "rows": len(df)
        }
        doc_id = add_doc_record(file_name, "json", path, size, schema=schema)
        rows_text = df.astype(str).to_dict(orient="records")
        rows_text = [json.dumps(r, ensure_ascii=False) for r in rows_text]
        metas = [{"source": file_name, "doc_id": doc_id, "type": "table"} for _ in rows_text]
        add_table_rows(rows_text, metas, collection_name="tables")
        return {"doc_id": doc_id, "rows": len(rows_text)}

    # --------------------------------------------------------
    # Case F: Excel (XLSX, multiple sheets possible)
    # --------------------------------------------------------
    elif mime == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
        sheets = load_table_xlsx(data)   # returns {sheet_name: DataFrame}
        stats = {}
        for sheet_name, df in sheets.items():
            schema = {
                "sheet": sheet_name,
                "columns": list(df.columns),
                "dtypes": df.dtypes.astype(str).to_dict(),
                "rows": len(df)
            }
            doc_id = add_doc_record(
                f"{file_name}:{sheet_name}",  # record sheet separately
                "xlsx",
                path,
                size,
                schema=schema
            )
            rows_text = df.astype(str).to_dict(orient="records")
            rows_text = [json.dumps(r, ensure_ascii=False) for r in rows_text]
            metas = [
                {"source": file_name, "sheet": sheet_name, "doc_id": doc_id, "type": "table"}
                for _ in rows_text
            ]
            add_table_rows(rows_text, metas, collection_name="tables")
            stats[sheet_name] = len(rows_text)
        return {"doc_id": None, "sheets": stats}

    # --------------------------------------------------------
    # Case G: Unsupported binary formats
    # --------------------------------------------------------
    else:
        # Still record in doc_store, but note as unsupported
        doc_id = add_doc_record(file_name, "binary", path, size, notes="Unsupported for parsing")
        return {"doc_id": doc_id, "note": "Unsupported format for parsing"}