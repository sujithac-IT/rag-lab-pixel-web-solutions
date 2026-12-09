from __future__ import annotations

import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from modules.chunking import fixed_size_chunks
from modules.document_loader import extract_text, load_sample
from modules.embeddings import MODEL_NAME, encode, get_model
from modules.llm_engine import extractive_answer, gemini_is_configured, generate_with_gemini, no_rag_answer
from modules.retrieval import build_prompt, results_from_query
from modules.vector_store import query, replace_chunks

load_dotenv()
st.set_page_config(page_title="RAG LAB | Pixel Web Solutions", page_icon="🧪", layout="wide")

css_path = Path(__file__).parent / "assets" / "styles.css"
st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

for key, default in {"document_text": "", "source_name": "", "chunks": [], "is_indexed": False}.items():
    st.session_state.setdefault(key, default)


def workflow(active: str | None = None) -> None:
    stages = ["Document", "Extract", "Chunk", "Embed", "Vector DB", "Retrieve", "LLM", "Answer"]
    cells = []
    for stage in stages:
        style = "background:#176be6;border-color:#4ee7f2" if stage == active else ""
        cells.append(f'<span class="step" style="{style}">{stage}</span>')
    st.markdown('<div class="workflow">' + '<span class="arrow">→</span>'.join(cells) + '</div>', unsafe_allow_html=True)


def require_document() -> bool:
    if not st.session_state.document_text:
        st.warning("Load the sample handbook or upload a document first.")
        return False
    return True


st.markdown("""<div class="hero"><div class="eyebrow">PIXEL WEB SOLUTIONS · KNOWLEDGE CORNER</div><h1>RAG LAB</h1><p>Learn Retrieval-Augmented Generation by watching a real local pipeline work.</p></div>""", unsafe_allow_html=True)

section = st.sidebar.radio("Explore the lab", ["01 · Understand RAG", "02 · Chunking", "03 · Live RAG Pipeline", "04 · RAG vs No-RAG"])
st.sidebar.divider()
st.sidebar.caption("Local embedding model")
st.sidebar.code("all-MiniLM-L6-v2")
st.sidebar.caption("Answer mode")
st.sidebar.success("Gemini API" if gemini_is_configured() else "Extractive fallback (no API key)")

if section.startswith("01"):
    st.header("Understand RAG")
    st.write("A **Retrieval-Augmented Generation (RAG)** system lets an LLM consult your documents before it answers. Think of it as an open-book examination: the LLM is the student, your documents are the textbook, and retrieval finds the useful pages.")
    workflow()
    cards = [
        ("What is an LLM?", "A language model predicts helpful text from patterns learned during training. It does not automatically know your private or recent documents."),
        ("What does RAG add?", "RAG turns the question into a vector, finds semantically similar document chunks, then gives those chunks to the model as context."),
        ("Why prevent hallucinations?", "Without evidence, a model can sound confident while inventing details. RAG grounds the answer in shown sources and can say when information is missing."),
        ("Why use it with advanced AI?", "Even excellent models benefit from current, organisation-specific and citeable knowledge without retraining."),
    ]
    cols = st.columns(2)
    for i, (title, text) in enumerate(cards):
        cols[i % 2].markdown(f'<div class="info-card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
    st.subheader("The pipeline, in plain language")
    st.info("Input: a document and a question. Processing: split, embed, store, search. Output: an answer built from the retrieved evidence.")

elif section.startswith("02"):
    st.header("See how chunking works")
    st.write("Large documents do not fit neatly into retrieval. Chunking divides them into searchable passages; overlap carries a little context into the next passage.")
    left, right = st.columns([1, 1])
    with left:
        uploaded = st.file_uploader("Upload TXT, PDF or DOCX", type=["txt", "pdf", "docx"])
        if uploaded and st.button("Extract uploaded document", type="primary"):
            try:
                st.session_state.document_text = extract_text(uploaded)
                st.session_state.source_name = uploaded.name
                st.session_state.chunks, st.session_state.is_indexed = [], False
                st.success(f"Extracted {len(st.session_state.document_text):,} characters.")
            except Exception as exc:
                st.error(str(exc))
        if st.button("Load sample Company Handbook"):
            st.session_state.document_text = load_sample()
            st.session_state.source_name = "Company_Handbook.txt"
            st.session_state.chunks, st.session_state.is_indexed = [], False
            st.success("Sample handbook loaded.")
    with right:
        chunk_size = st.slider("Chunk size (characters)", 120, 1200, 420, 20)
        overlap = st.slider("Overlap (characters)", 0, 300, 70, 10)
        if st.button("Generate chunks", type="primary") and require_document():
            try:
                st.session_state.chunks = fixed_size_chunks(st.session_state.document_text, chunk_size, overlap)
                st.session_state.is_indexed = False
                st.success(f"Created {len(st.session_state.chunks)} chunks.")
            except ValueError as exc:
                st.error(str(exc))
    if st.session_state.document_text:
        with st.expander("Original extracted text", expanded=False):
            st.text(st.session_state.document_text)
    if st.session_state.chunks:
        workflow("Chunk")
        st.caption("Output: each card below is an independently searchable chunk.")
        for chunk in st.session_state.chunks:
            st.markdown(f"<div class='source-card'><b>{chunk['id']}</b> · characters {chunk['start']}–{chunk['end']}<br><br>{chunk['text']}</div>", unsafe_allow_html=True)

elif section.startswith("03"):
    st.header("Watch retrieval happen")
    st.write("This is the working pipeline: real embeddings are created locally and stored in a persistent ChromaDB collection.")
    workflow("Vector DB" if st.session_state.is_indexed else None)
    if not st.session_state.chunks:
        st.info("First use **02 · Chunking** to load a document and generate chunks.")
    else:
        if st.button("1. Embed and store chunks", type="primary"):
            try:
                with st.spinner(f"Loading {MODEL_NAME} and creating embeddings…"):
                    model = get_model()
                    vectors = encode(model, [item["text"] for item in st.session_state.chunks])
                    replace_chunks(st.session_state.chunks, vectors, st.session_state.source_name)
                st.session_state.is_indexed = True
                st.success(f"Stored {len(vectors)} vectors in the local vector database.")
            except Exception as exc:
                st.error(f"Embedding/storage failed: {exc}")
        question = st.text_input("Ask a question", placeholder="What should an intern do before taking leave?")
        top_k = st.slider("Retrieved chunks", 1, min(5, len(st.session_state.chunks)), min(3, len(st.session_state.chunks)))
        if st.button("2. Retrieve and generate", type="primary", disabled=not st.session_state.is_indexed):
            if not question.strip():
                st.warning("Enter a question first.")
            else:
                try:
                    with st.spinner("Embedding question and searching the vector database…"):
                        model = get_model()
                        raw = query(encode(model, [question])[0], top_k)
                        results = results_from_query(raw)
                    workflow("Retrieve")
                    st.subheader("Retrieved evidence")
                    for result in results:
                        st.markdown(f"<div class='source-card'><b>Chunk {result['metadata']['chunk_number']} · similarity {result['similarity']:.1%}</b><br><small>Source: {result['metadata']['source']}</small><br><br>{result['text']}</div>", unsafe_allow_html=True)
                    prompt = build_prompt(question, results)
                    with st.expander("Prompt constructed from retrieved context"):
                        st.code(prompt, language="text")
                    if gemini_is_configured():
                        answer = generate_with_gemini(prompt)
                        mode = "Gemini answer grounded in retrieved context"
                    else:
                        answer = extractive_answer(question, results)
                        mode = "Extractive demonstration mode — this is not an LLM-generated answer"
                    st.subheader("Answer")
                    st.success(mode)
                    st.write(answer)
                except Exception as exc:
                    st.error(f"Retrieval/generation failed: {exc}")

else:
    st.header("RAG vs No-RAG")
    st.write("Ask the same question two ways. The no-RAG side deliberately has no access to your uploaded handbook; the RAG side displays the evidence it used.")
    if not st.session_state.is_indexed:
        st.info("To compare, load, chunk, and embed a document in the previous sections first.")
    question = st.text_input("Comparison question", value="What should an intern do before taking leave?")
    if st.button("Compare answers", type="primary", disabled=not st.session_state.is_indexed):
        try:
            with st.spinner("Retrieving the document context…"):
                model = get_model()
                results = results_from_query(query(encode(model, [question])[0], 3))
            left, right = st.columns(2)
            with left:
                st.subheader("Without RAG")
                st.warning("Illustrative no-RAG response — not a live model answer")
                st.write(no_rag_answer(question))
            with right:
                st.subheader("With RAG")
                if gemini_is_configured():
                    st.success("Gemini + retrieved context")
                    st.write(generate_with_gemini(build_prompt(question, results)))
                else:
                    st.success("Extractive fallback + retrieved context")
                    st.write(extractive_answer(question, results))
                st.caption("Sources: " + ", ".join(f"chunk {x['metadata']['chunk_number']}" for x in results))
            st.info("RAG does not make a model perfect. It makes the evidence visible, current, and specific to the document you provide.")
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")
