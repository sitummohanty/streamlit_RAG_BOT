# ------------------------------------------------------------
# config.py — Central configuration & environment loader
#
# Purpose:
#   - Load environment variables (from .env file or system)
#   - Provide default paths and constants used across the project
#   - Centralize model names, chunking parameters, retrieval settings
#
# This file ensures that all modules (ingest, embeddings, rag_text, etc.)
# pull their settings from one place → easy to update/tune.
# ------------------------------------------------------------

import os
from dotenv import load_dotenv

# ------------------------------------------------------------
# 1. Load environment variables
# ------------------------------------------------------------
# Looks for a .env file in the project root (if present).
# Example .env:
#   GOOGLE_API_KEY=your_gemini_key
#   CHROMA_DIR=chroma_db
#   DATA_DIR=data
#   DOC_STORE=doc_store.json
#
# load_dotenv() makes these available via os.getenv().
load_dotenv()

# ------------------------------------------------------------
# 2. API Keys & Paths
# ------------------------------------------------------------

# Gemini API key — required for embeddings & generation.
# Default "" (empty) means Gemini features won’t work until key is set.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Path for ChromaDB persistent storage.
# This is where vector embeddings are stored on disk.
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")

# Directory for raw uploaded files (PDF/DOCX/TXT/CSV/JSON/XLSX).
# All ingested files are saved here for reference/re-ingestion.
DATA_DIR = os.getenv("DATA_DIR", "data")

# JSON file path for the document metadata registry (doc_store.json).
# This file records ingested documents: IDs, names, schemas, pages, etc.
DOC_STORE = os.getenv("DOC_STORE", "doc_store.json")

# ------------------------------------------------------------
# 3. Model names
# ------------------------------------------------------------

# Gemini embedding model used for converting text/rows → vector embeddings.
# "text-embedding-004" is Google’s recommended high-quality embedding model.
EMBED_MODEL = "text-embedding-004"

# Gemini generative model for answering questions & analysis.
# "gemini-1.5-flash" → optimized for speed + cost efficiency.
# Swap to "gemini-1.5-pro" if you need higher accuracy.
GEN_MODEL = "gemini-1.5-flash"

# ------------------------------------------------------------
# 4. Chunking & retrieval hyperparameters
# ------------------------------------------------------------

# Maximum characters (approx tokens) per chunk when splitting text docs.
# Important: smaller chunks → finer retrieval, but more embeddings.
CHUNK_SIZE = 1200

# Overlap characters between consecutive chunks.
# Ensures continuity so that context isn’t cut mid-sentence/paragraph.
CHUNK_OVERLAP = 200

# Default number of top results to retrieve from Chroma (for text or tables).
TOP_K = 5