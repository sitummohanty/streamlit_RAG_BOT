# ------------------------------------------------------------
# extractors.py — File content extractors
#
# Purpose:
#   - Provide low-level functions to read raw file bytes and
#     convert them into structured Python objects:
#       * Text strings (for PDFs, DOCX, TXT)
#       * Pandas DataFrames (for CSV, JSON, XLSX)
#
# These functions are called by ingest.py.
# After extraction:
#   - Text is cleaned → chunked → stored in Chroma ("docs" collection).
#   - Tables are rowified (json.dumps per row) → stored in Chroma ("tables").
#
# Notes:
#   - All inputs are raw bytes (from Streamlit uploader).
#   - We use BytesIO so libraries (PyPDF, python-docx, pandas) can treat them as file-like objects.
# ------------------------------------------------------------

from typing import Dict, Any, List, Tuple
from io import BytesIO

import pandas as pd
from pypdf import PdfReader              # For PDF parsing
from docx import Document                # For DOCX (Word) parsing

from .utils import simple_clean_text     # Utility for cleaning text (remove nulls, collapse whitespace)

# ------------------------------------------------------------
# 1. PDF text extraction
# ------------------------------------------------------------
def extract_text_pdf(file_bytes: bytes) -> Tuple[str, int]:
    """
    Extract text from a PDF file.

    Args:
        file_bytes: Raw PDF bytes.

    Returns:
        (text, pages):
            text: Concatenated plain text from all pages (cleaned).
            pages: Number of pages in the PDF.
    """
    reader = PdfReader(BytesIO(file_bytes))   # Create PdfReader from memory buffer
    pages = len(reader.pages)                 # Count total pages
    texts = []

    for i in range(pages):
        try:
            # pypdf provides .extract_text() — returns page text if available
            t = reader.pages[i].extract_text() or ""
        except Exception:
            # Some pages may throw errors (images, corrupted text)
            t = ""
        texts.append(t)

    # Join all page texts separated by blank lines
    text = "\n\n".join(texts)

    # Clean up null chars / whitespace before returning
    return simple_clean_text(text), pages

# ------------------------------------------------------------
# 2. DOCX (Word) text extraction
# ------------------------------------------------------------
def extract_text_docx(file_bytes: bytes) -> str:
    """
    Extract text from a Word DOCX file.

    Args:
        file_bytes: Raw DOCX bytes.

    Returns:
        text: Concatenated paragraphs as a single string.
    """
    doc = Document(BytesIO(file_bytes))       # Load document from bytes
    paras = [p.text for p in doc.paragraphs]  # Collect each paragraph's text
    return simple_clean_text("\n".join(paras))

# ------------------------------------------------------------
# 3. Plain text extraction
# ------------------------------------------------------------
def extract_text_txt(file_bytes: bytes) -> str:
    """
    Extract text from a plain .txt file.

    Args:
        file_bytes: Raw TXT bytes.

    Returns:
        text: Decoded & cleaned string.
    """
    # Decode using UTF-8, ignore errors (some txt may have weird encodings)
    return simple_clean_text(file_bytes.decode('utf-8', errors='ignore'))

# ------------------------------------------------------------
# 4. CSV table loader
# ------------------------------------------------------------
def load_table_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Load a CSV file into a Pandas DataFrame.

    Args:
        file_bytes: Raw CSV bytes.

    Returns:
        df: DataFrame with rows/columns parsed.
    """
    return pd.read_csv(BytesIO(file_bytes))

# ------------------------------------------------------------
# 5. JSON table loader
# ------------------------------------------------------------
def load_table_json(file_bytes: bytes) -> pd.DataFrame:
    """
    Load a JSON file into a Pandas DataFrame.

    Args:
        file_bytes: Raw JSON bytes.

    Returns:
        df: DataFrame with rows/columns parsed.
    
    Notes:
        - JSON can be either a list of records or a dict.
        - If dict, convert it into a DataFrame manually.
    """
    df = pd.read_json(BytesIO(file_bytes))
    if isinstance(df, dict):
        # Rare case: pd.read_json might return dict-like → wrap in DataFrame
        df = pd.DataFrame(df)
    return df

# ------------------------------------------------------------
# 6. Excel XLSX table loader
# ------------------------------------------------------------
def load_table_xlsx(file_bytes: bytes) -> Dict[str, pd.DataFrame]:
    """
    Load an Excel workbook (.xlsx) with possibly multiple sheets.

    Args:
        file_bytes: Raw XLSX bytes.

    Returns:
        dict: {sheet_name: DataFrame}
              One DataFrame per sheet in the workbook.
    """
    xls = pd.ExcelFile(BytesIO(file_bytes))   # Read workbook in memory
    sheets = {}
    for name in xls.sheet_names:              # Iterate through each sheet
        sheets[name] = xls.parse(name)        # Parse sheet into a DataFrame
    return sheets