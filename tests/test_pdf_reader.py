"""Tests for cross-platform PDF validation and text extraction."""

from pathlib import Path

import pymupdf
import pytest

from core.exceptions import FileTooLargeError, InvalidPDFError
from utils.pdfreader import extract_text, extract_text_from_bytes

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PDF = ROOT_DIR / "fresher1.pdf"


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_text_from_sample_fresher_pdf():
    assert SAMPLE_PDF.exists(), "Expected fresher1.pdf fixture to exist"
    text = extract_text(SAMPLE_PDF)
    assert len(text) > 50


def test_extract_text_from_valid_bytes():
    pdf_bytes = _make_pdf_bytes(["Jane Doe\nPython, Machine Learning, FastAPI"])
    text = extract_text_from_bytes(pdf_bytes, filename="jane.pdf")
    assert "Jane Doe" in text
    assert "FastAPI" in text


def test_rejects_empty_bytes():
    with pytest.raises(InvalidPDFError):
        extract_text_from_bytes(b"", filename="empty.pdf")


def test_rejects_non_pdf_bytes():
    with pytest.raises(InvalidPDFError):
        extract_text_from_bytes(b"This is plain text, not a PDF", filename="fake.pdf")


def test_rejects_corrupted_pdf_bytes():
    with pytest.raises(InvalidPDFError):
        extract_text_from_bytes(b"%PDF-1.7\ncorrupted garbage bytes", filename="bad.pdf")


def test_rejects_oversized_pdf():
    oversized = b"%PDF-1.7\n" + (b"0" * (6 * 1024 * 1024))
    with pytest.raises(FileTooLargeError):
        extract_text_from_bytes(oversized, filename="huge.pdf")


def test_rejects_too_many_pages():
    pdf_bytes = _make_pdf_bytes([f"Page {i}" for i in range(12)])
    with pytest.raises(InvalidPDFError):
        extract_text_from_bytes(pdf_bytes, filename="long.pdf")
