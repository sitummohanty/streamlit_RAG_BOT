# Streamlit RAG + Tabular Analytics Suite (Gemini + ChromaDB)

A modular document platform featuring:
- Ingest & Index (PDF, DOCX, TXT, CSV, JSON, XLSX)
- Text RAG Q&A (Gemini 1.5 Flash + ChromaDB)
- Tabular Q&A over CSV/JSON/XLSX
- Document Analysis (summaries, keywords, topics via LDA, NER, outline, classification, knowledge graph)
- Sentiment & Tone

## Quickstart

1) **Python & venv**
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
```

2) **Install deps**
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; import nltk; nltk.download('punkt'); nltk.download('vader_lexicon')"
```

3) **Set your Gemini key**
Create `.env` (copy from `.env.example`) and set:
```
GOOGLE_API_KEY=your_key_here
```

4) **Run**
```bash
streamlit run app/app.py
```

### Project Layout

```
app/
  app.py                 # Streamlit UI
  modules/
    config.py
    utils.py
    extractors.py
    chunkers.py
    embeddings.py
    vectorstore.py
    ingest.py
    rag_text.py
    tabular_qa.py
    analysis.py
data/                    # raw uploads
doc_store.json           # metadata registry
chroma_db/               # Chroma persistence
requirements.txt
.env.example
README.md
```

---

### Notes
- Embeddings: Gemini `text-embedding-004`
- Generation: Gemini `gemini-1.5-flash`
- Vector store: local persistent ChromaDB
- The app is intentionally modular; extend or swap modules as needed.
