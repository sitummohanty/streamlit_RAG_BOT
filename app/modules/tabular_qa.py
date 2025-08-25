# ------------------------------------------------------------
# tabular_qa.py — Query & Answer over tabular data (CSV, JSON, XLSX)
#
# Purpose:
#   - Provide functions to retrieve relevant rows from Chroma ("tables" collection)
#   - Build a context prompt for Gemini including schema + rows + user query
#   - Call Gemini to generate a grounded natural-language answer
#
# Flow:
#   1) Ingest.py converts each row into a JSON string + metadata → stored in Chroma ("tables").
#   2) retrieve_rows(): semantic search over those rows → return as structured dicts.
#   3) build_prompt(): build a clear, instructive prompt for Gemini with schema + rows + query.
#   4) answer(): run Gemini with the prompt → return natural language answer + supporting rows/schema.
# ------------------------------------------------------------

import json
from typing import Dict, Any, List

import pandas as pd                     # (not directly used here, but handy for schema ops / debugging)
import google.generativeai as genai     # Gemini SDK

from .config import GOOGLE_API_KEY, GEN_MODEL, TOP_K   # API key, model name, default top_k
from .vectorstore import query_table                  # our Chroma wrapper for table rows

# ------------------------------------------------------------
# 1. Configure Gemini client (if API key present)
# ------------------------------------------------------------
if GOOGLE_API_KEY:
    # One-time configuration of Gemini SDK. Without this, model calls will fail.
    genai.configure(api_key=GOOGLE_API_KEY)

# ------------------------------------------------------------
# 2. Retrieve relevant rows from Chroma
# ------------------------------------------------------------
def retrieve_rows(query: str, top_k: int = TOP_K):
    """
    Retrieve the most relevant rows for a natural-language query from the "tables" collection.
    
    Args:
        query: User's natural-language question (e.g., "employees who joined after 2021").
        top_k: How many rows to retrieve (default from config).
    
    Returns:
        rows: List of dicts like:
            [
                {
                    "row": {"Employee": "Alice", "Department": "HR", "JoinDate": "2020-05-12", "Salary": 60000},
                    "meta": {"source": "employees.csv", "schema": {...}}
                },
                ...
            ]
    """
    # Query Chroma: returns dict with keys: documents, metadatas, ids, distances.
    res = query_table(query, top_k=top_k, collection_name="tables")

    rows = []
    # res["documents"] is a nested list: [[row_as_json_str1, row_as_json_str2, ...]]
    # res["metadatas"] is nested similarly.
    for doc, meta in zip(res.get("documents", [[]])[0], res.get("metadatas", [[]])[0]):
        # Each row was stored as a JSON string during ingestion. Convert back to dict.
        rows.append({"row": json.loads(doc), "meta": meta})

    return rows

# ------------------------------------------------------------
# 3. Prompt builder for Gemini
# ------------------------------------------------------------
def build_prompt(query: str, schema_preview: Dict[str, Any], rows: List[Dict[str, Any]]) -> str:
    """
    Construct a detailed prompt for Gemini using:
      - The user query
      - A schema preview of the table (column names, types)
      - The retrieved rows (as JSON)

    Args:
        query: User's question
        schema_preview: Dict summarizing table structure (columns, types, row count, etc.)
        rows: List of row dicts (from retrieve_rows)

    Returns:
        A single string prompt, instructing Gemini to act as a data analyst.
    """
    # Pretty-print schema and rows as JSON strings so Gemini can parse them clearly.
    preview = json.dumps(schema_preview, ensure_ascii=False, indent=2)
    rows_text = json.dumps([r["row"] for r in rows], ensure_ascii=False, indent=2)

    # The instructions emphasize:
    #   - Use provided rows for filtering/aggregation
    #   - Say "not available" if info missing
    #   - Return concise answers + optionally bullet list of rows
    return f"""You are a data analyst. Use the provided table schema and rows to answer.
- If aggregation is requested, compute it logically from rows.
- If filters are requested, use the rows.
- If information is missing, say so.

User query: {query}

Schema preview:
{preview}

Matching rows:
{rows_text}

Return a concise answer and, if relevant, a short bullet list of key rows."""

# ------------------------------------------------------------
# 4. Generate final answer using Gemini
# ------------------------------------------------------------
def answer(query: str, schema_preview: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ask Gemini to generate a grounded answer using query + schema + rows.

    Args:
        query: User's question
        schema_preview: Dict with schema info
        rows: List of row dicts

    Returns:
        dict: {
            "answer": "<Gemini's answer string>",
            "rows": [...],         # the supporting rows
            "schema": {...}        # the schema preview
        }
    """
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY not set.")

    # Initialize model instance
    model = genai.GenerativeModel(GEN_MODEL)

    # Build the structured prompt
    prompt = build_prompt(query, schema_preview, rows)

    # Call Gemini API with the prompt
    out = model.generate_content(prompt)

    return {"answer": out.text, "rows": rows, "schema": schema_preview}