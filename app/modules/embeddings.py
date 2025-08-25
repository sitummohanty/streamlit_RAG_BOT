# ------------------------------------------------------------
# embeddings.py — Gemini embedding helper
#
# Purpose:
#   - Wrap Google Generative AI (Gemini) embedding API
#   - Provide a simple `embed_texts()` function for lists of strings
#   - Normalize output to always return a list of vector lists (2D array)
#
# Flow:
#   1) Configure Gemini client with API key
#   2) embed_texts():
#       - Check key present
#       - Call `genai.embed_content()`
#       - Normalize API’s response (since it can return multiple formats)
# ------------------------------------------------------------

from typing import List
import google.generativeai as genai

from .config import GOOGLE_API_KEY, EMBED_MODEL   # API key + embedding model name

# ------------------------------------------------------------
# 1. Configure Gemini client if API key is available
# ------------------------------------------------------------
if GOOGLE_API_KEY:
    # Sets the global API key for Google Generative AI
    # so subsequent genai.* calls can authenticate.
    genai.configure(api_key=GOOGLE_API_KEY)

# ------------------------------------------------------------
# 2. Embed text(s) into vector(s)
# ------------------------------------------------------------
def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of text strings using Gemini.

    Args:
        texts: List of text strings (each string will become a vector).

    Returns:
        List of embedding vectors (2D array):
            [
                [0.123, -0.456, ...],   # embedding for text[0]
                [0.789,  0.012, ...],   # embedding for text[1]
                ...
            ]

    Raises:
        RuntimeError if GOOGLE_API_KEY is not set.
    """
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY not set. Please configure your Gemini key.")

    # Call Gemini embedding API
    #   - model: which embedding model to use (e.g., "models/text-embedding-004")
    #   - content: one string OR list of strings
    res = genai.embed_content(model=EMBED_MODEL, content=texts)

    # Gemini’s embed_content() can return responses in slightly different shapes.
    # We normalize all cases to a List[List[float]].

    # Case 1: Single embedding (dict with key "embedding")
    if isinstance(res, dict) and 'embedding' in res:
        return [res['embedding']]   # wrap in a list for consistency

    # Case 2: Batch embeddings (dict with key "embeddings")
    if isinstance(res, dict) and 'embeddings' in res:
        # Each element may be {"values": [...]} or a raw list
        return [e['values'] if 'values' in e else e for e in res['embeddings']]

    # Case 3: Already in normalized form → just return
    return res
