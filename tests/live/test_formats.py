"""Live format smoke: real LibreOffice conversion, real Tesseract OCR, download.

Marked `live`: runs only in the prepared image (LibreOffice, Tesseract with
rus/eng data, Poppler). Every scenario records what the real tools actually
did; no OCR accuracy is claimed beyond the asserted substrings.
"""

import pytest
from fastapi.testclient import TestClient

from app.api.errors import OcrRequiredError
from app.main import app
from app.services.ingestion import OcrConfig, extract_canonical
from app.services.job_store import JobStore, get_job_store
from tests.helpers.docgen import make_docx
from tests.helpers.pdfgen import make_mixed_pdf, make_pdf

pytestmark = pytest.mark.live

OCR_ON = OcrConfig(enabled=True, dpi=200, languages="rus+eng", page_timeout_seconds=60)
OCR_OFF = OcrConfig(enabled=False, dpi=200, languages="rus+eng", page_timeout_seconds=60)


def _extract(tmp_path, source, config=OCR_ON, **kwargs):
    return extract_canonical(
        str(source),
        max_pages=100,
        normalized_pdf_path=kwargs.pop(
            "normalized_pdf_path", str(tmp_path / "normalized.pdf")
        ),
        canonical_text_path=str(tmp_path / "canonical.txt"),
        ocr_config=config,
        **kwargs,
    )


def test_docx_converts_with_real_libreoffice_cyrillic_roundtrip(tmp_path):
    docx = make_docx(
        tmp_path / "contract.docx",
        ["Договор поставки номер семь", "Срок оплаты тридцать дней"],
    )
    normalized = tmp_path / "normalized.pdf"

    doc = _extract(tmp_path, docx, normalized_pdf_path=str(normalized))

    assert normalized.read_bytes().startswith(b"%PDF-")
    assert doc.normalized_pdf_path == str(normalized)
    assert [span.page for span in doc.pages] == [1]
    span = doc.pages[0]
    page_text = doc.text[span.char_start : span.char_end]
    assert "Договор поставки номер семь" in page_text
    assert "Срок оплаты тридцать дней" in page_text
    assert doc.ocr_pages == []  # converted text layer, no OCR


def test_pdf_passthrough_normalized_is_source(tmp_path):
    pdf = make_pdf(tmp_path / "plain.pdf", ["Plain pdf page."])

    doc = _extract(tmp_path, pdf, normalized_pdf_path=pdf)

    assert doc.normalized_pdf_path == pdf


def test_scan_page_real_ocr_rus_eng(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "mixed.pdf",
        [("text", "Typed clause."), ("scan", "Scanned appendix termination notice")],
    )

    doc = _extract(tmp_path, pdf, normalized_pdf_path=pdf)

    assert doc.ocr_pages == [2]
    span = doc.pages[1]
    assert "termination notice" in doc.text[span.char_start : span.char_end]


def test_scan_page_ocr_disabled_fails_required(tmp_path):
    pdf = make_mixed_pdf(tmp_path / "mixed.pdf", [("scan", "scanned words")])

    with pytest.raises(OcrRequiredError):
        _extract(tmp_path, pdf, config=OCR_OFF, normalized_pdf_path=pdf)


def test_blank_page_recorded_without_invoking_ocr(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "doc.pdf", [("text", "alpha words"), ("blank", "")]
    )

    def forbidden_backend(pdf_path, page_number, config):
        raise AssertionError("OCR must not run for text/blank pages")

    doc = _extract(
        tmp_path, pdf, normalized_pdf_path=pdf, ocr_backend=forbidden_backend
    )

    assert doc.blank_pages == [2]
    assert doc.ocr_pages == []


class _PublishedJobStore(JobStore):
    def __init__(self, doc):
        self._doc = doc

    def get_document(self, doc_id):
        return self._doc

    def get_run(self, run_id):
        return {"status": "published"}


def test_normalized_download_after_real_conversion(tmp_path):
    docx = make_docx(tmp_path / "contract.docx", ["Пункт про скачивание источника"])
    normalized = tmp_path / "download.normalized.pdf"
    doc = _extract(tmp_path, docx, normalized_pdf_path=str(normalized))

    record = {
        "status": "completed",
        "accepted_run_id": "run-1",
        "normalized_pdf_path": doc.normalized_pdf_path,
    }
    app.dependency_overrides[get_job_store] = lambda: _PublishedJobStore(record)
    try:
        client = TestClient(app)
        response = client.get("/documents/d1/source")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content == normalized.read_bytes()
    assert response.content.startswith(b"%PDF-")


def test_download_unknown_document_404_envelope():
    class _Empty(JobStore):
        def get_document(self, doc_id):
            return None

    app.dependency_overrides[get_job_store] = lambda: _Empty()
    try:
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/documents/nope/source")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"
