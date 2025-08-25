# ------------------------------------------------------------
# analysis.py — Document-level NLP utilities
#
# Purpose:
#   - Summarization (extractive + Gemini abstractive)
#   - Keyword extraction (Gemini with a simple fallback)
#   - Topic modeling (LDA over multiple docs/paragraphs)
#   - NER (spaCy)
#   - Classification (Gemini zero-shot)
#   - Outline / TOC generation (Gemini)
#   - Knowledge graph triples (Gemini)
#   - Sentiment & tone (NLTK VADER + optional Gemini for tone attributes)
#
# Design:
#   - Keep heavy NLP models loaded lazily (_nlp, _sia) to avoid startup cost.
#   - Guard all Gemini calls behind GOOGLE_API_KEY; provide minimal fallbacks.
#   - Keep inputs/outputs simple (strings, lists, dicts) for easy UI wiring.
# ------------------------------------------------------------

import json
from typing import Dict, Any, List

import google.generativeai as genai          # Gemini SDK (text gen + embeddings ecosystem)
import spacy                                 # spaCy (NER, tokenization, etc.)
import nltk                                  # NLTK (VADER sentiment)
from nltk.sentiment import SentimentIntensityAnalyzer

# Classical ML for topics:
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

import networkx as nx                        # Reserved for graph-oriented ops (not used directly here)

from .config import GOOGLE_API_KEY, GEN_MODEL

# ------------------------------------------------------------
# 1) Configure Gemini (if key is present)
# ------------------------------------------------------------
if GOOGLE_API_KEY:
    # Sets a process-wide API key for google-generativeai
    genai.configure(api_key=GOOGLE_API_KEY)

# ------------------------------------------------------------
# 2) Lazy singletons for heavy models (spaCy + VADER)
# ------------------------------------------------------------
_nlp = None   # spaCy Language pipeline (en_core_web_sm)
_sia = None   # NLTK VADER sentiment analyzer

def _nlp_model():
    """
    Lazy-load and cache the spaCy English model.
    - Keeps app startup fast.
    - Ensures we only load the model the first time NER is requested.
    """
    global _nlp
    if _nlp is None:
        # Requires: `pip install "spacy[en_core_web_sm]"` or downloading the model
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

def _sia_model():
    """
    Lazy-load and cache the VADER sentiment analyzer.
    - Requires NLTK resource 'vader_lexicon' (download once).
      Example: `python -m nltk.downloader vader_lexicon`
    """
    global _sia
    if _sia is None:
        _sia = SentimentIntensityAnalyzer()
    return _sia

# ------------------------------------------------------------
# 3) Summarization
# ------------------------------------------------------------
def summarise(text: str, mode: str = "abstractive") -> str:
    """
    Summarize a document.

    Args:
        text: The raw document text.
        mode:
          - "extractive": naive sentence selection (fast, no API)
          - "abstractive": Gemini-generated concise summary

    Returns:
        A summary string.
    """
    if mode == "extractive":
        # Trivial extractive baseline:
        # - Split on '.' (very naive), trim empty pieces.
        # - Return first 5 non-empty "sentences".
        sents = [s.strip() for s in text.split('.') if s.strip()]
        return ". ".join(sents[:5])
    else:
        # Abstractive: ask Gemini to produce a structured summary.
        if not GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY not set.")
        model = genai.GenerativeModel(GEN_MODEL)
        prompt = (
            "Summarize the following document in 5-8 bullet points with headings.\n\n"
            + text[:15000]  # truncate to keep prompt size manageable
        )
        out = model.generate_content(prompt)
        return out.text

# ------------------------------------------------------------
# 4) Keyword extraction
# ------------------------------------------------------------
def keywords(text: str) -> List[str]:
    """
    Extract top keywords or short phrases.

    Behavior:
      - If Gemini is available: ask model to list top 10 keywords/phrases.
      - Fallback: pick words with length > 6 (very naive), deduplicate, top 10.
    """
    if not GOOGLE_API_KEY:
        words = [w for w in text.split() if len(w) > 6]
        # set() for uniqueness; list() to return a list; slice to cap count
        return list(set(words))[:10]

    model = genai.GenerativeModel(GEN_MODEL)
    out = model.generate_content(
        f"Extract top 10 keywords (single or two-word phrases) from this text:\n{text[:12000]}"
    )
    # Split lines, strip bullets/dashes, drop empties
    return [k.strip("-• \n") for k in out.text.split('\n') if k.strip()]

# ------------------------------------------------------------
# 5) Topic modeling (LDA)
# ------------------------------------------------------------
def topics(texts: List[str], n_topics: int = 5) -> Dict[str, List[str]]:
    """
    Discover latent topics across multiple 'documents' via LDA.

    Args:
        texts: A list of short documents (e.g., paragraphs). LDA works on corpora.
        n_topics: Number of topics to model.

    Returns:
        Dict mapping topic_i -> list of top terms.
    """
    # Vectorize with bag-of-words; filter very common/rare terms; remove English stopwords.
    vec = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')
    X = vec.fit_transform(texts)

    # Fit LDA (unsupervised topic model)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        learning_method='batch'
    )
    lda.fit(X)

    # Get human-readable top words per topic
    terms = vec.get_feature_names_out()
    out = {}
    for i, comp in enumerate(lda.components_):
        # Largest weights = most characteristic words for topic i
        top = comp.argsort()[-10:][::-1]
        out[f"topic_{i}"] = [terms[t] for t in top]
    return out

# ------------------------------------------------------------
# 6) Named Entity Recognition (NER) via spaCy
# ------------------------------------------------------------
def ner(text: str):
    """
    Run NER over text and return list of (entity_text, label_) tuples.
    Labels include: PERSON, ORG, GPE (locations), DATE, MONEY, etc.
    """
    nlp = _nlp_model()
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]

# ------------------------------------------------------------
# 7) Zero-shot classification (Gemini)
# ------------------------------------------------------------
def classify(text: str) -> str:
    """
    Classify into one of fixed labels:
      ["legal", "financial", "medical", "HR", "technical", "marketing", "general"]

    Returns the chosen label as a plain string.
    """
    if not GOOGLE_API_KEY:
        return "general"

    model = genai.GenerativeModel(GEN_MODEL)
    labels = ["legal", "financial", "medical", "HR", "technical", "marketing", "general"]
    prompt = (
        f"Classify this document into one of {labels}:\n{text[:8000]}\nReturn only the label."
    )
    out = model.generate_content(prompt)
    return out.text.strip()

# ------------------------------------------------------------
# 8) Outline / TOC generation (Gemini)
# ------------------------------------------------------------
def outline(text: str) -> List[str]:
    """
    Produce a structured outline: section titles + short notes.
    """
    if not GOOGLE_API_KEY:
        # Minimal fallback: just return a snippet so UI shows something.
        return [text[:120]]

    model = genai.GenerativeModel(GEN_MODEL)
    out = model.generate_content(
        "Create a structured outline (TOC) with section titles and short notes for this document:\n"
        + text[:15000]
    )
    # Split lines, strip leading bullets/dashes/spaces, drop empties
    return [l.strip(' -') for l in out.text.split('\n') if l.strip()]

# ------------------------------------------------------------
# 9) Knowledge graph triples (Gemini)
# ------------------------------------------------------------
def knowledge_graph_triples(text: str) -> List[tuple]:
    """
    Extract (subject, relation, object) triples as a list of tuples.
    """
    if not GOOGLE_API_KEY:
        return []

    model = genai.GenerativeModel(GEN_MODEL)
    prompt = (
        "Extract subject–relation–object triples from the text. "
        "Return 10 triples as lines 'subject | relation | object'.\n"
        + text[:12000]
    )
    out = model.generate_content(prompt)

    # Parse lines like: "A | relates_to | B"
    triples = []
    for line in out.text.split('\n'):
        if '|' in line:
            parts = [p.strip() for p in line.split('|')]
            if len(parts) >= 3:
                triples.append(tuple(parts[:3]))
    return triples

# ------------------------------------------------------------
# 10) Sentiment & tone
#     - Sentiment via VADER (rule-based polarity)
#     - Optional tone attributes via Gemini (formality, urgency, persuasion)
# ------------------------------------------------------------
def sentiment_tone(text: str) -> Dict[str, Any]:
    """
    Analyze sentiment and tone.

    Returns:
        {
          "sentiment": "positive|neutral|negative",
          "scores": {"neg": float, "neu": float, "pos": float, "compound": float},
          "formality": "low|medium|high|unknown",
          "urgency": "low|medium|high|unknown",
          "persuasion": "factual|emotional|authoritative|collaborative|unknown"
        }
    """
    # --- Sentiment (local, no API) ---
    sia = _sia_model()
    scores = sia.polarity_scores(text)
    # VADER thresholds:
    #   compound >  0.05 → positive
    #   compound < -0.05 → negative
    #   otherwise        → neutral
    label = (
        'positive' if scores['compound'] > 0.05
        else ('negative' if scores['compound'] < -0.05 else 'neutral')
    )

    # --- Tone via Gemini (optional) ---
    formality = urgency = persuasion = "unknown"
    if GOOGLE_API_KEY:
        model = genai.GenerativeModel(GEN_MODEL)
        prompt = (
            "Assess formality (low/medium/high), urgency (low/medium/high), and persuasion style "
            "(factual/emotional/authoritative/collaborative) for this text, "
            "return JSON with keys formality, urgency, persuasion:\n"
            + text[:6000]
        )
        out = model.generate_content(prompt)
        # Model should return pure JSON; be robust to formatting errors.
        try:
            extra = json.loads(out.text)
            formality = extra.get('formality', formality)
            urgency = extra.get('urgency', urgency)
            persuasion = extra.get('persuasion', persuasion)
        except Exception:
            # If parsing fails, leave tone fields as "unknown".
            pass

    return {
        "sentiment": label,
        "scores": scores,
        "formality": formality,
        "urgency": urgency,
        "persuasion": persuasion
    }