"""Text extraction helpers for uploaded CV documents (PDF, DOCX, TXT)."""

from io import BytesIO
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract plain text from PDF, DOCX, or UTF-8/Latin-1 text bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format '{ext or 'unknown'}' belum didukung. Gunakan PDF, DOCX, atau TXT."
        )

    if ext == ".pdf":
        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
    elif ext == ".docx":
        doc = Document(BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        text = "\n".join(paragraphs).strip()
    else:
        try:
            text = content.decode("utf-8").strip()
        except UnicodeDecodeError:
            text = content.decode("latin-1").strip()

    if not text:
        raise ValueError(
            f"Tidak ada teks yang bisa diekstrak dari '{filename}' (pastikan bukan hasil scan gambar tanpa teks)."
        )
    return text
