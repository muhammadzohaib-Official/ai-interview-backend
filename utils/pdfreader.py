"""Cross-platform PDF text extraction using PyMuPDF with optional OCR fallback."""

import os
import re
from pathlib import Path
from typing import Optional, Union

import pymupdf

from core.config import get_settings
from core.exceptions import FileTooLargeError, InvalidPDFError
from core.logging import get_logger

logger = get_logger(__name__)

PDF_MAGIC_PREFIX = b"%PDF-"


def _clean_extracted_text(raw_text: str, max_chars: int) -> str:
    """Normalize whitespace and cap length to keep LLM prompts token-efficient."""
    text = raw_text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if len(text) > max_chars:
        logger.info("Truncating extracted resume text from %d to %d chars", len(text), max_chars)
        text = text[:max_chars].rstrip()
    return text


def _resolve_tessdata_path() -> Optional[str]:
    """Locate tessdata directory from env/settings without relying on hardcoded OS paths."""
    settings = get_settings()
    candidates = [
        settings.tessdata_prefix,
        os.getenv("TESSDATA_PREFIX"),
        "/usr/share/tesseract-ocr/5/tessdata",
        "/usr/share/tesseract-ocr/4.00/tessdata",
        "/usr/share/tessdata",
        r"C:\Program Files\Tesseract-OCR\tessdata",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def _extract_from_document(doc: pymupdf.Document, max_pages: int, max_chars: int) -> str:
    """Extract readable text from an opened PyMuPDF document."""
    try:
        if doc.is_encrypted:
            raise InvalidPDFError(
                "The uploaded PDF is password-protected or encrypted and cannot be read."
            )

        page_count = len(doc)
        if page_count == 0:
            raise InvalidPDFError("The uploaded PDF contains no pages.")
        if page_count > max_pages:
            raise InvalidPDFError(
                f"Resume PDF exceeds the maximum allowed {max_pages} pages (received {page_count}).",
                details={"max_pages": max_pages, "received_pages": page_count},
            )

        tessdata_path = _resolve_tessdata_path()
        extracted_pages = []

        for page_index, page in enumerate(doc):
            page_text = page.get_text("text") or ""

            if not page_text.strip() and tessdata_path:
                try:
                    text_page = page.get_textpage_ocr(
                        language="eng",
                        dpi=200,
                        full=True,
                        tessdata=tessdata_path,
                    )
                    page_text = page.get_text(textpage=text_page) or ""
                except Exception as exc:
                    logger.warning(
                        "OCR fallback failed on page %d (continuing without OCR): %s",
                        page_index + 1,
                        exc,
                    )

            if page_text.strip():
                extracted_pages.append(page_text)
    finally:
        doc.close()

    combined = _clean_extracted_text("\n\n".join(extracted_pages), max_chars=max_chars)
    if not combined:
        raise InvalidPDFError(
            "No readable text could be extracted from the PDF. Please upload a text-based PDF resume."
        )
    return combined


def extract_text_from_bytes(pdf_bytes: bytes, *, filename: str = "resume.pdf") -> str:
    """Validate and extract text from raw PDF bytes (FastAPI UploadFile path)."""
    settings = get_settings()

    if not pdf_bytes:
        raise InvalidPDFError("Uploaded PDF file is empty.", details={"filename": filename})

    if len(pdf_bytes) > settings.max_pdf_size_bytes:
        raise FileTooLargeError(
            f"Resume PDF exceeds the maximum size limit of {settings.max_pdf_size_mb} MB.",
            details={
                "max_size_mb": settings.max_pdf_size_mb,
                "received_bytes": len(pdf_bytes),
            },
        )

    if not pdf_bytes.lstrip()[:5].startswith(PDF_MAGIC_PREFIX):
        raise InvalidPDFError(
            "Invalid file format. Only valid PDF documents are accepted.",
            details={"filename": filename},
        )

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        logger.warning("Failed to open uploaded PDF '%s': %s", filename, exc)
        raise InvalidPDFError(
            "Could not parse the uploaded PDF file. It may be corrupted.",
            details={"filename": filename},
        ) from exc

    return _extract_from_document(
        doc,
        max_pages=settings.max_pdf_pages,
        max_chars=settings.max_resume_chars,
    )


def extract_text(pdf_path: Union[str, Path]) -> str:
    """Extract text from a PDF file on disk (CLI and local tests)."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise InvalidPDFError(f"PDF file not found: {path}", details={"path": str(path)})

    return extract_text_from_bytes(path.read_bytes(), filename=path.name)
