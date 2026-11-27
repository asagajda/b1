"""Canonical ingestion tests: page spans, normalization, limits, failures."""

import pymupdf
import pytest

from app.api.errors import (
    DocumentPageUnreadableError,
    DocumentTooLargeError,
    NoExtractableTextError,
)
from app.services.ingestion import extract_canonical, normalize_text
from tests.helpers.pdfgen import make_numbered_pdf, make_pdf


def extract(tmp_path, pdf_path, max_pages=100):
    return extract_canonical(
        str(pdf_path),
        max_pages=max_pages,
        normalized_pdf_path=str(pdf_path),
        canonical_text_path=str(tmp_path / "canonical.txt"),
    )


def test_two_pages_preserve_page_numbers(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["First page alpha text.", "Second page beta text."])
    doc = extract(tmp_path, pdf)

    assert [span.page for span in doc.pages] == [1, 2]
    first, second = doc.pages
    assert first.char_start == 0
    assert second.char_start == first.char_end + 1  # single "\n" separator
    assert "First page alpha text." in doc.text[first.char_start : first.char_end]
    assert "Second page beta text." in doc.text[second.char_start : second.char_end]
    assert doc.blank_pages == []
    assert doc.ocr_pages == []


def test_normalize_text_nfc_and_newlines():
    assert normalize_text("é\r\nx\ry") == "é\nx\ny"
    # Decomposed form (e + combining acute U+0301) composes to one code point.
    decomposed = "Café"
    assert normalize_text(decomposed) == "Café"
    assert len(normalize_text(decomposed)) == 4
    once = normalize_text("é\r\nx\ry")
    assert normalize_text(once) == once  # idempotent


def test_extraction_is_deterministic_and_unicode_safe(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["Café über Straße ß"])
    first = extract(tmp_path, pdf)
    second = extract_canonical(
        pdf,
        max_pages=100,
        normalized_pdf_path=pdf,
        canonical_text_path=str(tmp_path / "canonical2.txt"),
    )
    assert first.text == second.text
    assert first.pages == second.pages
    span = first.pages[0]
    assert "Café über Straße ß" in first.text[span.char_start : span.char_end]


def test_blank_page_recorded_not_dropped(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["alpha page one", "", "gamma page three"])
    doc = extract(tmp_path, pdf)

    assert doc.blank_pages == [2]
    blank = doc.pages[1]
    assert blank.char_start == blank.char_end  # zero-width span
    assert "gamma page three" in doc.text[doc.pages[2].char_start : doc.pages[2].char_end]


def test_all_blank_document_rejected(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["", ""])
    with pytest.raises(NoExtractableTextError):
        extract(tmp_path, pdf)
    assert not (tmp_path / "canonical.txt").exists()


def test_100_pages_accepted_with_complete_coverage(tmp_path):
    pdf = make_numbered_pdf(tmp_path / "doc.pdf", 100)
    doc = extract(tmp_path, pdf)

    assert len(doc.pages) == 100
    assert doc.pages[0].page == 1
    assert doc.pages[-1].page == 100
    last = doc.pages[-1]
    assert "Page 100" in doc.text[last.char_start : last.char_end]
    # Complete coverage: the canonical text is exactly the joined page slices.
    assert "\n".join(doc.text[s.char_start : s.char_end] for s in doc.pages) == doc.text


def test_101_pages_rejected(tmp_path):
    pdf = make_numbered_pdf(tmp_path / "doc.pdf", 101)
    with pytest.raises(DocumentTooLargeError):
        extract(tmp_path, pdf)
    assert not (tmp_path / "canonical.txt").exists()


def test_page_extraction_failure_never_substitutes_empty(tmp_path, monkeypatch):
    pdf = make_numbered_pdf(tmp_path / "doc.pdf", 3)
    original = pymupdf.Page.get_text

    def fake_get_text(self, *args, **kwargs):
        if self.number == 1:  # 0-based → page 2
            raise RuntimeError("simulated extraction crash")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", fake_get_text)
    with pytest.raises(DocumentPageUnreadableError, match="Page 2"):
        extract(tmp_path, pdf)
    assert not (tmp_path / "canonical.txt").exists()


def test_canonical_text_persisted_atomically(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["persist me"])
    doc = extract(tmp_path, pdf)

    canonical = tmp_path / "canonical.txt"
    assert canonical.read_text(encoding="utf-8") == doc.text
    assert list(tmp_path.glob("*.tmp-*")) == []
