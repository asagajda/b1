"""Real-Tesseract OCR test over a generated mixed text/scan PDF.

Marked `ocr`: runs only in the prepared image (Tesseract + rus/eng data +
Poppler installed). The scan page text is Latin-script because base-14 PDF
fonts cannot round-trip Cyrillic through PyMuPDF-generated fixtures (see
tests/helpers/pdfgen.py); no OCR accuracy claim is made beyond the asserted
substring. Cyrillic OCR capability is provided by the rus traineddata in the
image and exercised on real documents by the live suite.
"""

import pytest

from app.api.errors import OcrRequiredError
from app.services.ingestion import OcrConfig, extract_canonical
from tests.helpers.pdfgen import make_mixed_pdf

pytestmark = pytest.mark.ocr

OCR_ON = OcrConfig(enabled=True, dpi=200, languages="eng", page_timeout_seconds=60)
OCR_OFF = OcrConfig(enabled=False, dpi=200, languages="eng", page_timeout_seconds=60)


def _extract(tmp_path, pdf, config):
    return extract_canonical(
        pdf,
        max_pages=100,
        normalized_pdf_path=pdf,  # PDF input: normalized form IS the source
        canonical_text_path=str(tmp_path / "canonical.txt"),
        ocr_config=config,
    )


def test_real_tesseract_recovers_scan_page_with_provenance(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "mixed.pdf",
        [
            ("text", "Typed contract clause one."),
            ("scan", "Scanned appendix termination notice"),
            ("blank", ""),
        ],
    )

    doc = _extract(tmp_path, pdf, OCR_ON)

    # The scan page's words are recovered by the real engine.
    scan_span = doc.pages[1]
    scan_text = doc.text[scan_span.char_start : scan_span.char_end]
    assert "termination notice" in scan_text
    # Provenance: only the scan page is marked; the blank page is separate.
    assert doc.ocr_pages == [2]
    assert doc.blank_pages == [3]
    assert [span.ocr_used for span in doc.pages] == [False, True, False]
    # The typed page came from the text layer, not OCR.
    typed_span = doc.pages[0]
    assert "Typed contract clause one." in doc.text[
        typed_span.char_start : typed_span.char_end
    ]


def test_real_scan_page_with_ocr_disabled_fails_required(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "mixed.pdf", [("text", "typed"), ("scan", "scanned words")]
    )

    with pytest.raises(OcrRequiredError):
        _extract(tmp_path, pdf, OCR_OFF)
    assert not (tmp_path / "canonical.txt").exists()
