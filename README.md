# RAG LAB — Retrieval-Augmented Generation Concept Demonstrator

A compact Streamlit teaching app for Pixel Web Solutions' Knowledge Corner. It demonstrates document extraction, fixed-size chunking, sentence-transformer embeddings, ChromaDB retrieval, and a transparent RAG vs No-RAG comparison.

## What it does

1. **Understand RAG** — a plain-language walkthrough and open-book-exam analogy.
2. **Chunking** — upload TXT, PDF, or DOCX; change chunk size and overlap; inspect the resulting chunks.
3. **Live pipeline** — generates local `all-MiniLM-L6-v2` embeddings, persists vectors in ChromaDB, retrieves matching chunks, shows similarity scores and the final context prompt.
4. **RAG vs No-RAG** — compares a labelled illustrative no-RAG response with the evidence-grounded RAG path.

Gemini is optional. Without `GEMINI_API_KEY`, the app uses a clearly marked extractive fallback that selects answer sentences from retrieved chunks; it never presents this as an LLM answer.

## Setup

Requires Python 3.10+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

The initial model run downloads `sentence-transformers/all-MiniLM-L6-v2`; later runs use the local cache. ChromaDB data is persisted in `.chroma_store/` and is recreated whenever chunks are re-indexed.

## Optional Gemini answers

Set this in `.env`:

```env
GEMINI_API_KEY=your_key_here
```

Then install the optional Gemini client:

```powershell
pip install google-generativeai
```

When absent, document extraction, chunking, embeddings, storage, retrieval, prompt construction, and comparison still work locally.

## Suggested live demo

1. Open **Chunking**, click **Load sample Company Handbook**, choose 420 characters / 70 overlap, and generate chunks.
2. In **Live RAG Pipeline**, click **Embed and store chunks**.
3. Ask: `What should an intern do before taking leave?`
4. Point out the retrieved leave-policy chunk, its score, and the context prompt.
5. Open **RAG vs No-RAG** and run the same question.
