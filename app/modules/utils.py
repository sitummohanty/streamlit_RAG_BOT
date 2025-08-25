# ------------------------------------------------------------
# utils.py — Utility functions for managing document metadata
#
# Purpose:
#   - Manage the "doc_store.json" file which acts as a registry of
#     all ingested documents (text or tables).
#   - Provide helper utilities for cleaning text and guessing MIME types.
#
#   "doc_store.json" is the app’s **catalog/index**:
#     [
#       {
#         "id": "uuid-1234",
#         "name": "report.pdf",
#         "type": "pdf",
#         "path": "data/report.pdf",
#         "size": 23456,
#         "created_at": 1724600000,
#         "pages": 5,
#         "schema": { ... },   # if table
#         "notes": "optional"
#       }
#     ]
#
#   This is separate from Chroma — doc_store.json doesn’t hold embeddings,
#   only metadata so you can show a list of what’s indexed.
# ------------------------------------------------------------

import os, json, time, uuid, re
from typing import Dict, Any, List
from .config import DOC_STORE, DATA_DIR   # paths defined in config.py

# ------------------------------------------------------------
# 1. Ensure base directories exist
# ------------------------------------------------------------
def ensure_dirs():
    """
    Create the data directory if it does not exist.
    This is where uploaded raw files are stored before processing.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

# ------------------------------------------------------------
# 2. Load / Save the doc_store.json metadata registry
# ------------------------------------------------------------
def load_doc_store() -> Dict[str, Any]:
    """
    Load the document metadata store (doc_store.json).
    
    Returns:
        Dict with at least {"docs": [...]}.
    
    Behavior:
        - If the file doesn’t exist, create an empty store and save it.
        - Always returns a Python dict parsed from JSON.
    """
    if not os.path.exists(DOC_STORE):
        save_doc_store({"docs": []})
    with open(DOC_STORE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_doc_store(store: Dict[str, Any]):
    """
    Save a Python dict to doc_store.json with pretty indentation.
    """
    with open(DOC_STORE, "w", encoding="utf-8") as f:
        json.dump(store, f, ensure_ascii=False, indent=2)

# ------------------------------------------------------------
# 3. Add new document record
# ------------------------------------------------------------
def add_doc_record(
    name: str,
    dtype: str,
    path: str,
    size: int,
    pages: int = None,
    schema=None,
    notes: str = ""
) -> str:
    """
    Add a new entry to the doc_store.json metadata registry.
    
    Args:
        name: Original filename (e.g., "report.pdf").
        dtype: Short type tag ("pdf", "docx", "txt", "csv", "json", "xlsx").
        path: Filesystem path where the file was saved (under DATA_DIR).
        size: File size in bytes.
        pages: Optional (for PDF/DOCX) → number of pages.
        schema: Optional (for tables) → dict with schema info.
        notes: Freeform field for extra annotations.
    
    Returns:
        doc_id: A UUID string assigned to this record.
    
    Behavior:
        - Loads the current doc_store.json
        - Appends a new document metadata dict with a fresh UUID
        - Saves back to disk
    """
    store = load_doc_store()
    doc_id = str(uuid.uuid4())
    store["docs"].append({
        "id": doc_id,
        "name": name,
        "type": dtype,
        "path": path,
        "size": size,
        "created_at": int(time.time()),   # epoch timestamp (seconds)
        "pages": pages,
        "schema": schema,
        "notes": notes
    })
    save_doc_store(store)
    return doc_id

# ------------------------------------------------------------
# 4. Look up a document by ID
# ------------------------------------------------------------
def get_doc_by_id(doc_id: str):
    """
    Find a document record in doc_store.json by its UUID.
    
    Args:
        doc_id: UUID string (as stored in "id").
    
    Returns:
        The matching dict if found, else None.
    """
    store = load_doc_store()
    for d in store.get("docs", []):
        if d["id"] == doc_id:
            return d
    return None

# ------------------------------------------------------------
# 5. Text cleaning utility
# ------------------------------------------------------------
def simple_clean_text(s: str) -> str:
    """
    Clean a raw text string by:
      - Removing NULL characters (\x00)
      - Collapsing multiple whitespace into a single space
      - Stripping leading/trailing spaces
    
    Useful when extracting from PDFs/DOCX which sometimes contain garbage characters.
    """
    s = s.replace('\x00', '')
    s = re.sub(r"\s+", " ", s)
    return s.strip()

# ------------------------------------------------------------
# 6. MIME type guessing based on file extension
# ------------------------------------------------------------
def guess_mime(filename: str) -> str:
    """
    Return a MIME type string based on the filename extension.
    
    This is useful when handling uploads, since Streamlit’s
    file uploader only gives you a file object, not a MIME type.
    
    Args:
        filename: e.g., "report.pdf", "data.xlsx".
    
    Returns:
        MIME type string, e.g., "application/pdf".
        Defaults to "application/octet-stream" if unknown.
    """
    ext = filename.lower().split('.')[-1]
    if ext in ["pdf"]:
        return "application/pdf"
    if ext in ["docx"]:
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if ext in ["txt"]:
        return "text/plain"
    if ext in ["csv"]:
        return "text/csv"
    if ext in ["json"]:
        return "application/json"
    if ext in ["xlsx"]:
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return "application/octet-stream"