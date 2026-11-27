"""Canonical page-addressable ingestion: PyMuPDF extraction + normalization.

Produces the canonical text and page spans that all downstream chunking,
offsets, and citations are defined against. DOCX sources are normalized to
PDF via headless LibreOffice first. Substantive no-text pages (scans AND
vector/content-stream pages) go through page-selective local Tesseract OCR
with per-page provenance; genuinely blank pages are recorded separately.
"""

import os
import shutil
import signal
import subprocess
import tempfile
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pymupdf

from app.api.errors import (
    DocxConversionFailedError,
    DocumentPageUnreadableError,
    DocumentTooLargeError,
    NoExtractableTextError,
    OcrRequiredError,
)

PDF_SIGNATURE = b"%PDF-"
DOCX_SIGNATURE = b"PK\x03\x04"  # zip local file header; a DOCX is a zip container
SIGNATURE_WINDOW = 1024


def _tool_version(binary: str) -> str:
    """First line of `<binary> --version`, or "unavailable" (never raises)."""
    try:
        proc = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    first_line = proc.stdout.strip().splitlines()
    return first_line[0].strip() if first_line and first_line[0].strip() else "unavailable"


@lru_cache(maxsize=1)
def resolve_tool_identities() -> dict[str, str]:
    """Resolved converter/OCR engine identities for the index fingerprint.

    Cached per process: tool versions cannot change under a running container.
    A missing tool resolves to "unavailable" — a deterministic, distinct
    identity, so indexes built with and without the tool never collide.
    """
    return {
        "libreoffice": _tool_version("soffice"),
        "tesseract": _tool_version("tesseract"),
    }


def normalized_pdf_path_for(source_path: str, *, upload_dir: str, doc_id: str) -> str:
    """Server-side normalized-PDF location for an uploaded source.

    PDF uploads are their own normalized form; DOCX uploads convert to a
    deterministic server-generated path next to them.
    """
    if source_path.lower().endswith(".pdf"):
        return source_path
    return os.path.join(upload_dir, f"{doc_id}.normalized.pdf")


def convert_docx_to_pdf(source_path: str, *, output_path: str, timeout_seconds: float) -> None:
    """Convert DOCX to PDF with headless LibreOffice.

    Safety contract: argument list (no shell), a fresh temporary user profile
    per call (no shared-profile lock, no trusted macro sources — headless
    --convert-to never executes document macros under the default macro
    security level), a server-generated output directory, an explicit timeout
    with a process-GROUP kill (soffice forks soffice.bin; killing only the
    parent would orphan it), and an atomic promote into output_path. Converter
    stdout/stderr never appear in error messages (they may carry document
    content).
    """
    outdir = tempfile.mkdtemp(prefix="docx-convert-")
    profile = tempfile.mkdtemp(prefix="lo-profile-")
    try:
        argv = [
            "soffice",
            "--headless",
            "--norestore",
            "--nolockcheck",
            f"-env:UserInstallation=file://{profile}",
            "--convert-to",
            "pdf:writer_pdf_Export",
            "--outdir",
            outdir,
            source_path,
        ]
        try:
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            raise DocxConversionFailedError("DOCX converter is not available") from exc
        try:
            proc.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            raise DocxConversionFailedError("DOCX conversion timed out") from exc
        if proc.returncode != 0:
            raise DocxConversionFailedError(
                f"DOCX conversion failed with exit code {proc.returncode}"
            )
        produced = os.path.join(outdir, f"{Path(source_path).stem}.pdf")
        if not os.path.isfile(produced):
            raise DocxConversionFailedError("DOCX conversion produced no output")
        tmp_out = f"{output_path}.tmp-{uuid.uuid4().hex}"
        try:
            shutil.copyfile(produced, tmp_out)  # outdir may be another filesystem
            os.replace(tmp_out, output_path)
        except BaseException:
            try:
                os.unlink(tmp_out)
            except OSError:
                pass
            raise
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
        shutil.rmtree(profile, ignore_errors=True)


def _default_converter(source_path: str, output_path: str) -> None:
    from app.config import settings

    convert_docx_to_pdf(
        source_path,
        output_path=output_path,
        timeout_seconds=settings.docx_convert_timeout_seconds,
    )


def _sniff_source_format(source_path: str) -> str:
    """'pdf' or 'docx' by magic bytes (mirrors the upload-time check)."""
    try:
        with open(source_path, "rb") as handle:
            header = handle.read(SIGNATURE_WINDOW)
    except OSError as exc:
        raise DocumentPageUnreadableError("Document could not be read") from exc
    if header.startswith(DOCX_SIGNATURE):
        return "docx"
    if PDF_SIGNATURE in header:
        return "pdf"
    raise DocumentPageUnreadableError("Document is neither a PDF nor a DOCX")


@dataclass(frozen=True)
class OcrConfig:
    """Page-selective OCR policy; resolved from settings unless injected."""

    enabled: bool
    dpi: int
    languages: str
    page_timeout_seconds: float

    @classmethod
    def from_settings(cls) -> "OcrConfig":
        from app.config import settings

        return cls(
            enabled=settings.ocr_enabled,
            dpi=settings.ocr_dpi,
            languages=settings.ocr_languages,
            page_timeout_seconds=settings.ocr_page_timeout_seconds,
        )


def _tesseract_ocr_page(pdf_path: str, page_number: int, config: OcrConfig) -> str:
    """Default OCR backend: render ONE page via Poppler, read it with Tesseract.

    Heavy adapters import lazily so the module stays importable in the fast
    test environment (which has neither poppler nor tesseract).
    """
    from pdf2image import convert_from_path
    import pytesseract

    images = convert_from_path(
        pdf_path, dpi=config.dpi, first_page=page_number, last_page=page_number
    )
    return pytesseract.image_to_string(
        images[0], lang=config.languages, timeout=config.page_timeout_seconds
    )


OcrBackend = Callable[[str, int, OcrConfig], str]


@dataclass(frozen=True)
class PageSpan:
    page: int  # 1-based
    char_start: int  # code-point offset into CanonicalDocument.text, inclusive
    char_end: int  # exclusive; equals char_start for a blank page
    ocr_used: bool = False


@dataclass(frozen=True)
class CanonicalDocument:
    text: str
    pages: list[PageSpan]
    normalized_pdf_path: str
    canonical_text_path: str
    ocr_pages: list[int] = field(default_factory=list)
    blank_pages: list[int] = field(default_factory=list)


def normalize_text(raw: str) -> str:
    """NFC + newline normalization applied before any offset is assigned."""
    return unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n"))


def _persist_canonical_text(text: str, canonical_text_path: str) -> None:
    """Write the canonical text atomically (temp file + os.replace)."""
    directory = os.path.dirname(canonical_text_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f"{canonical_text_path}.tmp-{uuid.uuid4().hex}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, canonical_text_path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def extract_canonical(
    source_path: str,
    *,
    max_pages: int,
    normalized_pdf_path: str,
    canonical_text_path: str,
    converter=None,
    ocr_config: OcrConfig | None = None,
    ocr_backend: OcrBackend | None = None,
) -> CanonicalDocument:
    """Extract per-page text into one canonical document with exact spans.

    A DOCX source is first converted to ``normalized_pdf_path`` (LibreOffice
    headless by default; ``converter(source_path, output_path)`` is the test
    seam), and every page limit/format check applies to the CONVERTED PDF.
    Pages are joined with a single "\\n" separator that belongs to no span.
    A page whose extraction raises fails the whole document — an empty page
    is never substituted silently.

    Page classification: a page with a text layer is used as-is (never OCR'd,
    even with figures). A no-text page is substantive when it carries images
    OR vector drawings (content-stream data — not only embedded rasters);
    substantive pages go through ``ocr_backend`` (local Tesseract by default)
    or fail OCR_REQUIRED when OCR is disabled, and empty/failed OCR output
    fails the page. A no-text page with neither images nor drawings is
    genuinely blank and recorded in ``blank_pages``.
    """
    if _sniff_source_format(source_path) == "docx":
        (converter or _default_converter)(source_path, normalized_pdf_path)
        pdf_path = normalized_pdf_path
    else:
        pdf_path = source_path

    if ocr_config is None:
        ocr_config = OcrConfig.from_settings()
    if ocr_backend is None:
        ocr_backend = _tesseract_ocr_page

    try:
        document = pymupdf.open(pdf_path)
    except Exception as exc:
        raise DocumentPageUnreadableError("Document could not be opened as PDF") from exc

    with document:
        page_count = document.page_count
        if page_count == 0:
            raise NoExtractableTextError("PDF has no pages")
        if page_count > max_pages:
            raise DocumentTooLargeError(
                f"PDF has {page_count} pages; maximum is {max_pages}"
            )

        page_texts: list[str] = []
        page_ocr_used: list[bool] = []
        ocr_pages: list[int] = []
        for index in range(page_count):
            page = document.load_page(index)
            try:
                raw = page.get_text("text", sort=True)
            except Exception as exc:
                raise DocumentPageUnreadableError(
                    f"Page {index + 1} could not be extracted"
                ) from exc
            text = normalize_text(raw)
            if text.strip():
                page_texts.append(text)
                page_ocr_used.append(False)
                continue

            substantive = bool(page.get_images(full=True)) or bool(page.get_drawings())
            if not substantive:
                page_texts.append(text)
                page_ocr_used.append(False)
                continue

            page_number = index + 1
            if not ocr_config.enabled:
                raise OcrRequiredError(
                    f"Page {page_number} has no text layer and OCR is disabled"
                )
            try:
                ocr_text = ocr_backend(pdf_path, page_number, ocr_config)
            except Exception as exc:
                raise DocumentPageUnreadableError(
                    f"Page {page_number} OCR failed"
                ) from exc
            text = normalize_text(ocr_text).strip()
            if not text:
                raise DocumentPageUnreadableError(
                    f"Page {page_number} OCR produced no text"
                )
            page_texts.append(text)
            page_ocr_used.append(True)
            ocr_pages.append(page_number)

    spans: list[PageSpan] = []
    blank_pages: list[int] = []
    position = 0
    for index, page_text in enumerate(page_texts):
        spans.append(
            PageSpan(
                page=index + 1,
                char_start=position,
                char_end=position + len(page_text),
                ocr_used=page_ocr_used[index],
            )
        )
        if not page_text.strip():
            blank_pages.append(index + 1)
        position += len(page_text) + 1  # +1 for the inter-page separator

    if len(blank_pages) == page_count:
        raise NoExtractableTextError("PDF contains no extractable text")

    text = "\n".join(page_texts)
    _persist_canonical_text(text, canonical_text_path)

    return CanonicalDocument(
        text=text,
        pages=spans,
        normalized_pdf_path=normalized_pdf_path,
        canonical_text_path=canonical_text_path,
        ocr_pages=ocr_pages,
        blank_pages=blank_pages,
    )
