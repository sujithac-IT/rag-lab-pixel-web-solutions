"""Safe text extraction for the document types supported by the demo."""
from __future__ import annotations

from pathlib import Path
import fitz
from docx import Document

SUPPORTED_EXTENSIONS = {"txt", "pdf", "docx"}


def validate_upload(uploaded_file) -> None:
    extension = Path(uploaded_file.name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Please upload a TXT, PDF, or DOCX file.")
    if uploaded_file.size > 10 * 1024 * 1024:
        raise ValueError("For this demonstration, files must be 10 MB or smaller.")


def extract_text(uploaded_file) -> str:
    validate_upload(uploaded_file)
    extension = Path(uploaded_file.name).suffix.lower()
    payload = uploaded_file.getvalue()
    if extension == ".txt":
        return payload.decode("utf-8", errors="replace").strip()
    if extension == ".pdf":
        pdf = fitz.open(stream=payload, filetype="pdf")
        return "\n".join(page.get_text() for page in pdf).strip()
    document = Document(__import__("io").BytesIO(payload))
    return "\n".join(p.text for p in document.paragraphs).strip()


def load_sample() -> str:
    path = Path(__file__).resolve().parent.parent / "sample_documents" / "company_handbook.txt"
    return path.read_text(encoding="utf-8")
