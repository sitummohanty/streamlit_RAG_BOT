# ------------------------------------------------------------
# app.py — Streamlit UI for a complete RAG + Tabular + Analytics suite
#
# This file wires together:
#   • Ingestion (PDF/DOCX/TXT/CSV/JSON/XLSX) → extraction → chunking → embeddings → Chroma
#   • RAG Q&A over unstructured text (Gemini 1.5 Flash + Chroma retrieval)
#   • Tabular Q&A over structured rows (CSV/JSON/XLSX)
#   • Document analysis (summaries, keywords, topics/LDA, NER, outline, classification, triples)
#   • Sentiment & tone (VADER + optional Gemini tone attributes)
#
# Design principles:
#   1) Keep the UI thin: it calls functions from modules/ to stay modular.
#   2) Make every action explicit (buttons) to avoid unintended calls.
#   3) Show intermediate context (retrieved passages / rows) for transparency.
# ------------------------------------------------------------

# ---- Stdlib & third-party imports used directly by the UI ----
import os, json, io                  # OS utilities, JSON, byte/file handling
import pandas as pd                  # For displaying tabular previews in Streamlit
import streamlit as st               # The UI framework

# ---- Local module imports (all business logic lives in modules/) ----
# Configuration values such as directories and sensible defaults:
from modules.config import DATA_DIR, TOP_K

# Utilities: directory creation and reading the doc metadata registry (doc_store.json):
from modules.utils import ensure_dirs, load_doc_store

# Ingestion pipeline entry-point: save → extract → chunk → embed → store:
from modules.ingest import ingest_file

# RAG over text documents:
#  - retrieve(): semantic search from Chroma
#  - answer(): build a RAG prompt with retrieved context and call Gemini
from modules.rag_text import retrieve as retrieve_text, answer as answer_text

# Tabular Q&A:
#  - retrieve_rows(): find the most relevant rows (as JSON strings) in Chroma
#  - answer(): provide schema + rows + question → Gemini for the final answer
from modules.tabular_qa import retrieve_rows, answer as answer_table

# Analysis utilities (paste-in text):
#  - summarise(), keywords(), topics(), ner(), classify(), outline(),
#    knowledge_graph_triples(), sentiment_tone()
from modules.analysis import (
    summarise, keywords, topics, ner, classify, outline,
    knowledge_graph_triples, sentiment_tone
)

# ---- Base Streamlit page configuration ----
# page_title: sets the browser tab title.
# layout="wide": gives us more horizontal space for tables/passages.
st.set_page_config(page_title="RAG + Tabular + Analytics Suite", layout="wide")

# A fun, descriptive page title displayed at the top of the UI:
st.title("📚 RAG + 📊 Tabular + 🧠 Analytics (Gemini + Chroma)")

# Ensure required directories exist (e.g., data/ for raw uploads).
# This keeps the app from crashing on first run if folders are missing.
ensure_dirs()

# ------------------------------------------------------------
# SIDEBAR — Ingest & Index
# This is where users drag & drop files to index them into Chroma.
# ------------------------------------------------------------
with st.sidebar:
    st.header("Ingest & Index")

    # File uploader:
    #  - "accept_multiple_files=True" lets users drop several files at once.
    #  - "type=[...]" filters to supported formats.
    uploaded = st.file_uploader(
        "Upload files",
        type=["pdf","docx","txt","csv","json","xlsx"],
        accept_multiple_files=True
    )

    # If the user provided files, loop through them and ingest one by one.
    if uploaded:
        for up in uploaded:
            # Visual feedback while we process (extract → chunk → embed → store).
            with st.spinner(f"Ingesting {up.name}..."):
                # ingest_file() returns stats like {"chunks": N} or {"rows": N} or sheet details.
                # Internally it will:
                #   - Save file under data/
                #   - Extract text (PDF/DOCX/TXT) or rows (CSV/JSON/XLSX)
                #   - Chunk text or prepare row-docs
                #   - Add to the relevant Chroma collection (docs/tables)
                #   - Record metadata in doc_store.json
                stats = ingest_file(up.name, up.read())

                # A small success toast with a summary of what got indexed.
                st.success(f"Indexed {up.name}: {stats}")

    # Additional informational line showing where raw files are saved.
    st.divider()
    st.caption("Data directory: " + DATA_DIR)

    # Optional manual rerun button.
    # In modern Streamlit (≥1.27) use st.rerun(). This forces the script to restart from top.
    if st.button("Refresh doc store"):
        st.rerun()

# ------------------------------------------------------------
# MAIN — Tabs for each major capability:
#   1) RAG Q&A (Text)
#   2) Tabular Q&A
#   3) Document Analysis
#   4) Sentiment & Tone
#   5) Doc Store (metadata viewer)
# ------------------------------------------------------------
tabs = st.tabs([
    "💬 RAG Q&A (Text)",
    "📊 Tabular Q&A",
    "🧾 Document Analysis",
    "😊 Sentiment & Tone",
    "📦 Doc Store"
])

# ------------------------------------------------------------
# TAB 1 — RAG over unstructured text documents
# Flow:
#   - User enters a question
#   - We retrieve top-k chunks from Chroma (semantic)
#   - Show them so the user can inspect grounding
#   - (Optional) Build a RAG prompt and call Gemini for an answer
# ------------------------------------------------------------
with tabs[0]:
    st.subheader("RAG over text documents")

    # Free-text question typed by the user.
    q = st.text_input("Ask a question about your text docs:")

    # How many chunks to retrieve from the vector store.
    # More isn't always better; 3–8 is often a good sweet spot.
    topk = st.number_input("Top-K passages", min_value=1, max_value=20, value=TOP_K)

    # First button: just retrieve relevant passages (no generation yet).
    if st.button("Search", key="rag_search") and q:
        with st.spinner("Retrieving..."):
            # retrieve_text() -> [{ "content": chunk_text, "meta": {...}} ...]
            # meta typically includes "source" filename and "doc_id".
            ctxs = retrieve_text(q, top_k=int(topk))

        if not ctxs:
            # Nothing matched in Chroma — either not indexed or question mismatched.
            st.warning("No matches.")
        else:
            # Display the retrieved chunks (context) for transparency/debugging.
            st.write("### Top matching passages")
            for i, c in enumerate(ctxs, 1):
                meta = c['meta']
                # Show source & doc_id so the user can trace each passage back.
                st.markdown(
                    f"**{i}. {meta.get('source','?')}** — doc_id: `{meta.get('doc_id','')}`"
                )
                # Show a snippet of the chunk content. Limiting length keeps UI snappy.
                st.code(c['content'][:1200])

            # Second button: now that we have context, call Gemini to produce an answer.
            if st.button("Generate Answer", key="rag_answer"):
                with st.spinner("Generating..."):
                    # answer_text() internally builds a prompt:
                    #   - includes the question + the retrieved contexts
                    #   - instructs Gemini to answer ONLY from context
                    out = answer_text(q, ctxs)

                # Final grounded answer (often with inline citations like (source)).
                st.markdown("### Answer")
                st.write(out["answer"])

# ------------------------------------------------------------
# TAB 2 — Tabular Q&A (CSV/JSON/XLSX)
# Flow:
#   - User asks a data question (filters/aggregations)
#   - We retrieve the most relevant rows (as text) from Chroma 'tables' collection
#   - Show a DataFrame preview so user sees what we’re answering from
#   - Send schema + rows + question to Gemini for a concise answer
# ------------------------------------------------------------
with tabs[1]:
    st.subheader("Query CSV/JSON/XLSX as tables")

    # A natural-language question about the table(s).
    q2 = st.text_input("Ask a data question (e.g., total revenue in 2024):")

    # How many rows to retrieve (as row-doc chunks). Larger values may be slower but more complete.
    topk2 = st.number_input("Top-K rows", min_value=1, max_value=50, value=TOP_K, key="topk2")

    # First: retrieve rows only.
    if st.button("Retrieve Rows", key="tab_retrieve") and q2:
        with st.spinner("Retrieving rows..."):
            # retrieve_rows() returns a list like:
            #   [{"row": {"colA": "...", ...}, "meta": {...}}, ...]
            rows = retrieve_rows(q2, top_k=int(topk2))

        if not rows:
            st.warning("No matching rows.")
        else:
            # Attempt to pull a schema from metadata of the first row (if provided by ingest).
            schema_preview = {}
            if rows and rows[0].get("meta"):
                schema_preview = rows[0]["meta"].get("schema", {})

            # Display a preview dataframe of the retrieved rows (max 50 to keep UI responsive).
            st.write("### Matching Rows (preview)")
            preview_df = pd.DataFrame([r["row"] for r in rows][:50])
            st.dataframe(preview_df, use_container_width=True)

            # Second: ask Gemini to answer using (schema + rows + query).
            if st.button("Generate Data Answer", key="tab_answer"):
                with st.spinner("Generating answer..."):
                    out = answer_table(q2, schema_preview, rows)

                st.markdown("### Answer")
                st.write(out["answer"])

# ------------------------------------------------------------
# TAB 3 — Document Analysis (paste text)
# The user pastes any text; we run multiple NLP utilities.
#   - Abstractive/extractive summaries
#   - Keywords
#   - Topics via LDA
#   - NER
#   - Outline/TOC
#   - Classification by domain
#   - Knowledge graph triples
# ------------------------------------------------------------
with tabs[2]:
    st.subheader("Advanced Document Analysis (paste text or sample)")

    # Freeform text area. Keep height moderate; everything else is on-demand via buttons.
    txt = st.text_area("Paste document text here:", height=240)

    # Three columns of actions for a compact control panel.
    colA, colB, colC = st.columns(3)

    # Column A — summarization & keywords
    with colA:
        if st.button("Summarize (abstractive)"):
            with st.spinner("Summarizing..."):
                # Gemini-based abstractive summary (requires GOOGLE_API_KEY).
                st.write(summarise(txt, mode="abstractive"))

        if st.button("Summarize (extractive)"):
            with st.spinner("Summarizing..."):
                # Heuristic extractive summary (no model required).
                st.write(summarise(txt, mode="extractive"))

        if st.button("Keywords"):
            with st.spinner("Extracting keywords..."):
                # Gemini-based keywords with a simple fallback if no key.
                st.write(keywords(txt))

    # Column B — topics, NER, outline
    with colB:
        if st.button("Topics (LDA)"):
            with st.spinner("Topic modeling..."):
                # LDA performs better if you pass multiple "documents".
                # We split the pasted text into paragraphs to approximate documents.
                toks = [p for p in txt.split("\n\n") if p.strip()]
                st.json(topics(toks[:20], n_topics=5))

        if st.button("NER"):
            with st.spinner("Recognizing entities..."):
                # Uses spaCy model (en_core_web_sm). Make sure it's installed.
                st.write(ner(txt))

        if st.button("Outline/TOC"):
            with st.spinner("Outlining..."):
                # Gemini creates a structured outline: section titles + short notes.
                st.write(outline(txt))

    # Column C — classification, knowledge triples
    with colC:
        if st.button("Classify"):
            with st.spinner("Classifying..."):
                # Zero-shot classification into categories (legal/financial/...).
                st.write(classify(txt))

        if st.button("Knowledge Graph Triples"):
            with st.spinner("Extracting triples..."):
                # Ask Gemini to produce lines like "subject | relation | object".
                st.write(knowledge_graph_triples(txt))

# ------------------------------------------------------------
# TAB 4 — Sentiment & Tone
# VADER provides sentiment scores; Gemini optionally adds tone attributes.
#   - sentiment: positive/neutral/negative
#   - scores: neg/neu/pos/compound
#   - formality/urgency/persuasion (Gemini) or heuristic fallback
# ------------------------------------------------------------
with tabs[3]:
    st.subheader("Sentiment & Tone Analysis (paste text)")

    # Separate text area to avoid overwriting TAB 3 input.
    tx2 = st.text_area("Paste text:", height=180, key="tone_text")

    if st.button("Analyze Tone"):
        with st.spinner("Analyzing..."):
            # Returns a dict like:
            # {
            #   "sentiment": "negative",
            #   "scores": {...},
            #   "formality": "high|medium|low|unknown",
            #   "urgency": "high|medium|low|unknown",
            #   "persuasion": "authoritative|collaborative|emotional|factual|unknown"
            # }
            st.json(sentiment_tone(tx2))

# ------------------------------------------------------------
# TAB 5 — Doc Store
# Shows the current metadata registry (doc_store.json).
# This is your "catalog" of ingested items (names, types, schema, timestamps).
# ------------------------------------------------------------
with tabs[4]:
    st.subheader("doc_store.json")

    # Optional manual reload (causes the app to restart from the top):
    if st.button("Refresh doc store"):
        try:
            st.rerun()                  # Streamlit ≥ 1.27
        except AttributeError:
            # Fallback for older Streamlit. Remove if you don't need backward compat.
            st.experimental_rerun()

    # Always reads the current file; no caching, so it's up to date on each render.
    st.json(load_doc_store())