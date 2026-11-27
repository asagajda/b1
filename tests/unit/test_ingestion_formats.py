"""Format-ingestion tests: DOCX conversion, OCR policy, tool identities, download.

The fast environment has no LibreOffice/Tesseract, so converter and OCR
engines are deterministic fakes here; real-tool coverage lives in
tests/ocr/test_mixed_pdf.py and tests/live/test_formats.py.

Catches: converter argv drift (shell injection, shared profiles, missing
timeouts), orphaned soffice processes on timeout, stdout/stderr leaking into
error messages, DOCX accepted without conversion, page limits checked before
conversion, OCR invoked on text pages, substantive no-text pages (including
vector-only pages) silently dropped, OCR_REQUIRED downgraded to empty text,
fabricated ocr_pages/provenance, and download gating bypasses.
"""

import os
import signal
import subprocess

import pytest

from app.api.errors import (
    DocxConversionFailedError,
    DocumentPageUnreadableError,
    DocumentTooLargeError,
)
from app.services.ingestion import (
    convert_docx_to_pdf,
    extract_canonical,
    normalized_pdf_path_for,
    resolve_tool_identities,
)
from tests.helpers.docgen import make_docx
from tests.helpers.pdfgen import make_numbered_pdf, make_pdf


@pytest.fixture(autouse=True)
def _clear_tool_identity_cache():
    resolve_tool_identities.cache_clear()
    yield
    resolve_tool_identities.cache_clear()


def _completed(stdout: str):
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def test_resolve_tool_identities_uses_version_first_lines(monkeypatch):
    outputs = {
        "soffice": "LibreOffice 25.2.3.2 520(Build:2)\n",
        "tesseract": "tesseract 5.5.0\nleptonica-1.84.1\n",
    }

    def fake_run(argv, **kwargs):
        return _completed(outputs[argv[0]])

    monkeypatch.setattr(subprocess, "run", fake_run)

    identities = resolve_tool_identities()

    assert identities == {
        "libreoffice": "LibreOffice 25.2.3.2 520(Build:2)",
        "tesseract": "tesseract 5.5.0",
    }


def test_resolve_tool_identities_missing_binary_is_unavailable(monkeypatch):
    def fake_run(argv, **kwargs):
        raise FileNotFoundError(argv[0])

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert resolve_tool_identities() == {
        "libreoffice": "unavailable",
        "tesseract": "unavailable",
    }


def test_resolve_tool_identities_timeout_is_unavailable(monkeypatch):
    def fake_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert resolve_tool_identities()["libreoffice"] == "unavailable"


def test_resolve_tool_identities_empty_output_is_unavailable(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: _completed(""))

    assert resolve_tool_identities()["tesseract"] == "unavailable"


def test_resolve_tool_identities_is_cached(monkeypatch):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv[0])
        return _completed("tool 1.0\n")

    monkeypatch.setattr(subprocess, "run", fake_run)

    first = resolve_tool_identities()
    second = resolve_tool_identities()

    assert first is second
    assert calls == ["soffice", "tesseract"], "resolution runs once per process"


# === DOCX conversion (converter faked; real LibreOffice runs in live tests) ===


def _extract(tmp_path, source, **kwargs):
    kwargs.setdefault("max_pages", 100)
    kwargs.setdefault("normalized_pdf_path", str(tmp_path / "normalized.pdf"))
    kwargs.setdefault("canonical_text_path", str(tmp_path / "canonical.txt"))
    return extract_canonical(str(source), **kwargs)


def test_docx_converts_then_extracts_with_stable_pages(tmp_path):
    docx = make_docx(tmp_path / "contract.docx", ["Пункт первый", "Пункт второй"])

    def fake_converter(source_path, output_path):
        assert source_path == docx
        make_pdf(output_path, ["Converted page one text.", "Converted page two text."])

    doc = _extract(tmp_path, docx, converter=fake_converter)

    assert os.path.isfile(doc.normalized_pdf_path)
    assert [span.page for span in doc.pages] == [1, 2]
    first, second = doc.pages
    assert "Converted page one text." in doc.text[first.char_start : first.char_end]
    assert "Converted page two text." in doc.text[second.char_start : second.char_end]
    assert (tmp_path / "canonical.txt").read_text(encoding="utf-8") == doc.text


def test_pdf_input_never_invokes_converter(tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["Plain pdf page."])

    def forbidden_converter(source_path, output_path):
        raise AssertionError("converter must not run for PDF input")

    doc = _extract(tmp_path, pdf, converter=forbidden_converter)
    assert "Plain pdf page." in doc.text


def test_non_pdf_non_docx_magic_rejected(tmp_path):
    fake = tmp_path / "program.docx"
    fake.write_bytes(b"MZ\x90\x00" + b"\x00" * 64)
    with pytest.raises(DocumentPageUnreadableError):
        _extract(tmp_path, fake)
    assert not (tmp_path / "canonical.txt").exists()


def test_page_limit_enforced_after_conversion(tmp_path):
    docx = make_docx(tmp_path / "big.docx", ["many pages"])

    def fake_converter(source_path, output_path):
        make_numbered_pdf(output_path, 101)

    with pytest.raises(DocumentTooLargeError):
        _extract(tmp_path, docx, converter=fake_converter)
    assert not (tmp_path / "canonical.txt").exists()


def test_normalized_pdf_path_for():
    assert normalized_pdf_path_for("/up/a.pdf", upload_dir="/up", doc_id="d1") == "/up/a.pdf"
    assert (
        normalized_pdf_path_for("/up/a.docx", upload_dir="/up", doc_id="d1")
        == "/up/d1.normalized.pdf"
    )
    assert (
        normalized_pdf_path_for("/up/A.DOCX", upload_dir="/up", doc_id="d1")
        == "/up/d1.normalized.pdf"
    )


# === LibreOffice runner contract (Popen faked) ===


class _FakePopen:
    """Records construction/communication; programmed outcome per test."""

    instances: list["_FakePopen"] = []
    returncode = 0
    write_output = True
    raise_timeout = False
    raise_oserror = False
    waited = False

    def __init__(self, argv, stdout=None, stderr=None, start_new_session=None):
        if type(self).raise_oserror:
            raise FileNotFoundError(argv[0])
        self.argv = list(argv)
        self.start_new_session = start_new_session
        self.pid = 4242
        self.returncode = type(self).returncode
        type(self).instances.append(self)

    def communicate(self, timeout=None):
        self.communicate_timeout = timeout
        if type(self).raise_timeout:
            raise subprocess.TimeoutExpired(cmd=self.argv, timeout=timeout)
        if type(self).write_output:
            outdir = self.argv[self.argv.index("--outdir") + 1]
            stem = os.path.splitext(os.path.basename(self.argv[-1]))[0]
            make_pdf(os.path.join(outdir, f"{stem}.pdf"), ["converted"])
        return b"convert ok", b"secret-document-content"

    def wait(self):
        type(self).waited = True
        return self.returncode


@pytest.fixture
def fake_popen(monkeypatch):
    _FakePopen.instances = []
    _FakePopen.returncode = 0
    _FakePopen.write_output = True
    _FakePopen.raise_timeout = False
    _FakePopen.raise_oserror = False
    _FakePopen.waited = False
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    return _FakePopen


def test_convert_argv_list_fresh_profile_and_cleanup(tmp_path, fake_popen):
    docx = make_docx(tmp_path / "c.docx", ["text"])
    out1 = tmp_path / "n1.pdf"
    out2 = tmp_path / "n2.pdf"

    convert_docx_to_pdf(docx, output_path=str(out1), timeout_seconds=42)
    convert_docx_to_pdf(docx, output_path=str(out2), timeout_seconds=42)

    first, second = fake_popen.instances
    argv = first.argv
    assert isinstance(argv, list) and all(isinstance(a, str) for a in argv)
    assert argv[0] == "soffice"
    assert "--headless" in argv
    assert argv[argv.index("--convert-to") + 1] == "pdf:writer_pdf_Export"
    assert argv[-1] == docx
    assert first.start_new_session is True
    assert first.communicate_timeout == 42
    profiles = [
        a.removeprefix("-env:UserInstallation=file://")
        for a in (first.argv + second.argv)
        if a.startswith("-env:UserInstallation=file://")
    ]
    assert len(profiles) == 2 and profiles[0] != profiles[1], "fresh profile per call"
    for proc in (first, second):
        outdir = proc.argv[proc.argv.index("--outdir") + 1]
        assert not os.path.exists(outdir), "conversion outdir cleaned up"
    for profile in profiles:
        assert not os.path.exists(profile), "profile dir cleaned up"
    assert out1.read_bytes().startswith(b"%PDF-")
    assert out2.read_bytes().startswith(b"%PDF-")


def test_convert_timeout_kills_process_group(tmp_path, fake_popen, monkeypatch):
    fake_popen.raise_timeout = True
    kills = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: kills.append((pgid, sig)))
    docx = make_docx(tmp_path / "c.docx", ["text"])

    with pytest.raises(DocxConversionFailedError):
        convert_docx_to_pdf(docx, output_path=str(tmp_path / "n.pdf"), timeout_seconds=5)

    (proc,) = fake_popen.instances
    assert kills == [(proc.pid, signal.SIGKILL)]
    assert fake_popen.waited, "killed process must be reaped"
    assert not (tmp_path / "n.pdf").exists()


def test_convert_nonzero_exit_hides_output_content(tmp_path, fake_popen):
    fake_popen.returncode = 3
    docx = make_docx(tmp_path / "c.docx", ["text"])

    with pytest.raises(DocxConversionFailedError) as excinfo:
        convert_docx_to_pdf(docx, output_path=str(tmp_path / "n.pdf"), timeout_seconds=5)

    assert "3" in str(excinfo.value)
    assert "secret-document-content" not in str(excinfo.value)
    assert not (tmp_path / "n.pdf").exists()


def test_convert_missing_output_fails(tmp_path, fake_popen):
    fake_popen.write_output = False
    docx = make_docx(tmp_path / "c.docx", ["text"])

    with pytest.raises(DocxConversionFailedError):
        convert_docx_to_pdf(docx, output_path=str(tmp_path / "n.pdf"), timeout_seconds=5)
    assert not (tmp_path / "n.pdf").exists()


def test_convert_missing_binary_fails(tmp_path, fake_popen):
    fake_popen.raise_oserror = True
    docx = make_docx(tmp_path / "c.docx", ["text"])

    with pytest.raises(DocxConversionFailedError):
        convert_docx_to_pdf(docx, output_path=str(tmp_path / "n.pdf"), timeout_seconds=5)


# === OCR policy (engine faked; real Tesseract runs in ocr/live tests) ===

from app.api.errors import OcrRequiredError  # noqa: E402
from app.services.ingestion import OcrConfig  # noqa: E402
from app.services.chunker import chunk_canonical_text  # noqa: E402
from tests.helpers.pdfgen import make_mixed_pdf  # noqa: E402

OCR_CFG = OcrConfig(enabled=True, dpi=200, languages="rus+eng", page_timeout_seconds=30)
OCR_OFF = OcrConfig(enabled=False, dpi=200, languages="rus+eng", page_timeout_seconds=30)


class FakeOcrBackend:
    """Deterministic OCR engine stand-in recording every invocation."""

    def __init__(self, text="OCR recovered text.", exc=None):
        self._text = text
        self._exc = exc
        self.calls = []

    def __call__(self, pdf_path, page_number, config):
        self.calls.append((pdf_path, page_number, config))
        if self._exc is not None:
            raise self._exc
        return self._text


def test_text_pages_never_invoke_ocr(tmp_path):
    pdf = make_mixed_pdf(tmp_path / "doc.pdf", [("text", "alpha"), ("text", "beta")])
    backend = FakeOcrBackend()

    doc = _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)

    assert backend.calls == []
    assert doc.ocr_pages == []
    assert all(not span.ocr_used for span in doc.pages)


def test_image_only_page_invokes_ocr_with_provenance(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "doc.pdf", [("text", "typed page"), ("scan", "scanned page")]
    )
    backend = FakeOcrBackend(text="Recovered scan words.")

    doc = _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)

    assert len(backend.calls) == 1
    called_path, called_page, called_config = backend.calls[0]
    # For PDF input the opened document IS the source (no conversion).
    assert called_path == pdf
    assert called_page == 2
    assert called_config is OCR_CFG
    assert doc.ocr_pages == [2]
    assert doc.pages[0].ocr_used is False
    assert doc.pages[1].ocr_used is True
    span = doc.pages[1]
    assert "Recovered scan words." in doc.text[span.char_start : span.char_end]


def test_vector_only_page_is_substantive_and_ocr_invoked(tmp_path):
    # The competitor's gap: no text AND no embedded image, only content-stream
    # drawing data. Such pages must still reach the OCR engine.
    pdf = make_mixed_pdf(tmp_path / "doc.pdf", [("text", "typed"), ("vector", "")])
    backend = FakeOcrBackend(text="vector page words")

    doc = _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)

    assert [call[1] for call in backend.calls] == [2]
    assert doc.ocr_pages == [2]
    assert doc.blank_pages == []


def test_ocr_disabled_substantive_page_fails_ocr_required(tmp_path):
    pdf = make_mixed_pdf(tmp_path / "doc.pdf", [("text", "typed"), ("scan", "scanned")])

    with pytest.raises(OcrRequiredError):
        _extract(tmp_path, pdf, ocr_config=OCR_OFF, ocr_backend=FakeOcrBackend())
    assert not (tmp_path / "canonical.txt").exists()


@pytest.mark.parametrize("empty", ["", "   ", "\n\x0c \n"])
def test_empty_ocr_output_fails_page_not_dropped(tmp_path, empty):
    pdf = make_mixed_pdf(tmp_path / "doc.pdf", [("text", "typed"), ("scan", "scanned")])
    backend = FakeOcrBackend(text=empty)

    with pytest.raises(DocumentPageUnreadableError, match="Page 2"):
        _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)
    assert not (tmp_path / "canonical.txt").exists()


def test_ocr_engine_failure_fails_page(tmp_path):
    pdf = make_mixed_pdf(tmp_path / "doc.pdf", [("text", "typed"), ("scan", "scanned")])
    backend = FakeOcrBackend(exc=RuntimeError("tesseract died"))

    with pytest.raises(DocumentPageUnreadableError, match="Page 2"):
        _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)


def test_blank_page_recorded_without_ocr(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "doc.pdf", [("text", "alpha"), ("blank", ""), ("text", "gamma")]
    )
    backend = FakeOcrBackend()

    doc = _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)

    assert backend.calls == []
    assert doc.blank_pages == [2]
    assert doc.ocr_pages == []
    blank = doc.pages[1]
    assert blank.char_start == blank.char_end
    assert blank.ocr_used is False


def test_mixed_document_spans_exact_with_ocr_text(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "doc.pdf",
        [("text", "Page one typed."), ("scan", "Page two scan."), ("blank", "")],
    )
    backend = FakeOcrBackend(text="Page two recovered.")

    doc = _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)

    assert doc.ocr_pages == [2]
    assert doc.blank_pages == [3]
    assert len(doc.pages) == 3
    for span in doc.pages:
        slice_ = doc.text[span.char_start : span.char_end]
        if span.page == 1:
            assert "Page one typed." in slice_
        elif span.page == 2:
            assert "Page two recovered." in slice_
        else:
            assert slice_ == ""
    # The inter-page slicing invariant still holds over OCR-produced text.
    assert "\n".join(doc.text[s.char_start : s.char_end] for s in doc.pages) == doc.text


def test_chunk_provenance_marks_ocr_pages(tmp_path):
    pdf = make_mixed_pdf(
        tmp_path / "doc.pdf", [("text", "typed page one."), ("scan", "scanned page two.")]
    )
    backend = FakeOcrBackend(text="scanned page two recovered words.")

    doc = _extract(tmp_path, pdf, ocr_config=OCR_CFG, ocr_backend=backend)
    chunks = chunk_canonical_text(doc.text, doc.pages, doc_id="d1", doc_title="T")

    assert chunks, "expected at least one chunk"
    for chunk in chunks:
        overlaps_ocr_page = chunk["page_from"] <= 2 <= chunk["page_to"]
        assert chunk["ocr_used"] is overlaps_ocr_page


# === Normalized-source download gating (route wrapper is covered live) ===

from app.api.errors import (  # noqa: E402
    DocumentNotFoundError,
    DocumentNotReadyError,
    ReindexRequiredError,
)
from app.services.job_store import JobStore  # noqa: E402


class _FakeJobStore(JobStore):
    """JobStore with record lookups stubbed; no Redis touched."""

    def __init__(self, doc, run):
        self._doc = doc
        self._run = run

    def get_document(self, doc_id):
        return self._doc

    def get_run(self, run_id):
        return self._run


def _published_doc(path):
    return {
        "status": "completed",
        "accepted_run_id": "run-1",
        "normalized_pdf_path": str(path),
    }


def test_download_unknown_document_404(tmp_path):
    store = _FakeJobStore(None, None)
    with pytest.raises(DocumentNotFoundError):
        store.resolve_source_download("nope")


@pytest.mark.parametrize("status", ["pending", "processing"])
def test_download_unfinished_document_409(tmp_path, status):
    doc = {"status": status, "accepted_run_id": "", "normalized_pdf_path": ""}
    store = _FakeJobStore(doc, None)
    with pytest.raises(DocumentNotReadyError):
        store.resolve_source_download("d1")


def test_download_failed_document_409(tmp_path):
    doc = {"status": "failed", "accepted_run_id": "", "error_message": "boom",
           "normalized_pdf_path": ""}
    store = _FakeJobStore(doc, None)
    with pytest.raises(DocumentNotReadyError):
        store.resolve_source_download("d1")


def test_download_legacy_document_reindex_required(tmp_path):
    # Completed before run publication existed: no accepted run recorded.
    doc = {"status": "completed", "accepted_run_id": "", "normalized_pdf_path": ""}
    store = _FakeJobStore(doc, None)
    with pytest.raises(ReindexRequiredError):
        store.resolve_source_download("d1")


def test_download_unpublished_run_reindex_required(tmp_path):
    doc = _published_doc(tmp_path / "n.pdf")
    store = _FakeJobStore(doc, {"status": "persisted"})
    with pytest.raises(ReindexRequiredError):
        store.resolve_source_download("d1")


def test_download_missing_normalized_file_404(tmp_path):
    doc = _published_doc(tmp_path / "gone.pdf")
    store = _FakeJobStore(doc, {"status": "published"})
    with pytest.raises(DocumentNotFoundError, match="[Nn]ormalized source"):
        store.resolve_source_download("d1")


def test_download_published_returns_server_path(tmp_path):
    normalized = tmp_path / "d1.normalized.pdf"
    normalized.write_bytes(b"%PDF-1.7 normalized")
    doc = _published_doc(normalized)
    store = _FakeJobStore(doc, {"status": "published"})

    assert store.resolve_source_download("d1") == str(normalized)


def test_numbered_heading_survives_extraction_into_chunk_sections(tmp_path):
    """Plain-PDF ingestion yields real section metadata end to end.

    Latin script: base-14 PDF fonts cannot round-trip Cyrillic in generated
    fixtures (same constraint as the eval contracts).
    """
    from app.services.chunker import chunk_canonical_text

    body = "The Customer shall pay each invoice within 30 calendar days."
    pdf = make_pdf(
        tmp_path / "contract.pdf",
        ["4.2. Payment terms", body],
    )

    doc = _extract(tmp_path, pdf)
    chunks = chunk_canonical_text(doc.text, doc.pages, "d", "t")

    assert chunks[0]["section"] == "4.2. Payment terms"
    # Canonical text and offsets are exactly the extractor's, unmodified.
    for chunk in chunks:
        assert doc.text[chunk["char_start"] : chunk["char_end"]] == chunk["text"]
