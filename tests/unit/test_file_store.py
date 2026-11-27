"""Upload storage safety tests: limits, signatures, atomic paths, cleanup."""

import asyncio
import hashlib
import io

import pytest
from starlette.datastructures import Headers, UploadFile

from app.api.errors import EmptyUploadError, UnsupportedMediaTypeError, UploadTooLargeError
from app.services.file_store import save_upload

PDF_BYTES = b"%PDF-1.7\n" + b"x" * 2048
MAX = 100_000


def make_upload(
    data: bytes, filename: str = "report.pdf", content_type: str | None = "application/pdf"
) -> UploadFile:
    headers = Headers({"content-type": content_type}) if content_type is not None else None
    return UploadFile(file=io.BytesIO(data), filename=filename, headers=headers)


def remaining_files(directory) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def test_path_traversal_filename_never_used_as_path(tmp_path):
    stored = asyncio.run(
        save_upload(
            make_upload(PDF_BYTES, filename="../../etc/cron.d/evil.pdf"),
            upload_dir=str(tmp_path),
            max_bytes=MAX,
        )
    )
    final = tmp_path / stored.path.split("/")[-1]
    assert final.parent == tmp_path
    assert final.name != "evil.pdf"
    assert final.name.endswith(".pdf")
    assert final.exists()
    # The client filename survives only as metadata.
    assert stored.original_filename == "../../etc/cron.d/evil.pdf"


def test_zero_byte_upload_rejected_without_final_file(tmp_path):
    with pytest.raises(EmptyUploadError):
        asyncio.run(save_upload(make_upload(b""), upload_dir=str(tmp_path), max_bytes=MAX))
    assert remaining_files(tmp_path) == []


def test_wrong_signature_rejected_without_final_file(tmp_path):
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(
            save_upload(make_upload(b"plain text, no signature"), upload_dir=str(tmp_path), max_bytes=MAX)
        )
    assert remaining_files(tmp_path) == []

    # Signature beyond the 1024-byte window is not honored.
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(
            save_upload(make_upload(b"x" * 2000 + b"%PDF-1.7"), upload_dir=str(tmp_path), max_bytes=MAX)
        )
    assert remaining_files(tmp_path) == []

    # Leading junk within the window is tolerated (PDF 32000-1).
    stored = asyncio.run(
        save_upload(make_upload(b"\n\n%PDF-1.7\nbody"), upload_dir=str(tmp_path), max_bytes=MAX)
    )
    assert (tmp_path / stored.path.split("/")[-1]).exists()


def test_oversized_upload_aborts_and_removes_temp(tmp_path):
    with pytest.raises(UploadTooLargeError):
        asyncio.run(
            save_upload(
                make_upload(b"%PDF-1.7\n" + b"x" * 4096),
                upload_dir=str(tmp_path),
                max_bytes=1024,
            )
        )
    assert remaining_files(tmp_path) == []


def test_exactly_at_limit_accepted(tmp_path):
    data = b"%PDF-1.7\n" + b"y" * (1024 - 9)
    stored = asyncio.run(
        save_upload(make_upload(data), upload_dir=str(tmp_path), max_bytes=1024)
    )
    assert stored.size_bytes == 1024


def test_concurrent_uploads_get_distinct_paths(tmp_path):
    async def go():
        return await asyncio.gather(
            save_upload(make_upload(b"%PDF-1.7\nAAA"), upload_dir=str(tmp_path), max_bytes=MAX),
            save_upload(make_upload(b"%PDF-1.7\nBBB"), upload_dir=str(tmp_path), max_bytes=MAX),
        )

    first, second = asyncio.run(go())
    assert first.path != second.path
    assert (tmp_path / first.path.split("/")[-1]).read_bytes().endswith(b"AAA")
    assert (tmp_path / second.path.split("/")[-1]).read_bytes().endswith(b"BBB")


def test_sha256_and_size_match_known_bytes(tmp_path):
    stored = asyncio.run(save_upload(make_upload(PDF_BYTES), upload_dir=str(tmp_path), max_bytes=MAX))
    assert stored.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
    assert stored.size_bytes == len(PDF_BYTES)
    assert stored.content_type == "application/pdf"


def test_failure_removes_only_temp_file(tmp_path):
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("keep me")
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(save_upload(make_upload(b"garbage"), upload_dir=str(tmp_path), max_bytes=MAX))
    assert remaining_files(tmp_path) == ["sentinel.txt"]
    assert sentinel.read_text() == "keep me"


def test_extension_and_content_type_allowlist(tmp_path):
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(
            save_upload(make_upload(PDF_BYTES, filename="report.txt"), upload_dir=str(tmp_path), max_bytes=MAX)
        )
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(
            save_upload(make_upload(PDF_BYTES, content_type="text/plain"), upload_dir=str(tmp_path), max_bytes=MAX)
        )
    # Missing declared content-type is acceptable; the signature is authoritative.
    stored = asyncio.run(
        save_upload(make_upload(PDF_BYTES, content_type=None), upload_dir=str(tmp_path), max_bytes=MAX)
    )
    assert (tmp_path / stored.path.split("/")[-1]).exists()
    assert remaining_files(tmp_path) == [stored.path.split("/")[-1]]


DOCX_BYTES = b"PK\x03\x04" + b"fake-zip-body" * 16
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_docx_upload_accepted_with_docx_path(tmp_path):
    stored = asyncio.run(
        save_upload(
            make_upload(DOCX_BYTES, filename="contract.docx", content_type=DOCX_MIME),
            upload_dir=str(tmp_path),
            max_bytes=MAX,
        )
    )
    final = tmp_path / stored.path.split("/")[-1]
    assert final.name.endswith(".docx")
    assert final.read_bytes() == DOCX_BYTES
    assert stored.original_filename == "contract.docx"


def test_docx_content_type_optional_but_signature_authoritative(tmp_path):
    # octet-stream and missing content types stay acceptable; the PK signature decides.
    for content_type in ("application/octet-stream", None):
        stored = asyncio.run(
            save_upload(
                make_upload(DOCX_BYTES, filename="c.docx", content_type=content_type),
                upload_dir=str(tmp_path),
                max_bytes=MAX,
            )
        )
        assert (tmp_path / stored.path.split("/")[-1]).exists()


def test_extension_signature_mismatch_rejected(tmp_path):
    # .docx extension with PDF bytes: the per-extension signature check refuses.
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(
            save_upload(
                make_upload(PDF_BYTES, filename="sneaky.docx", content_type=DOCX_MIME),
                upload_dir=str(tmp_path),
                max_bytes=MAX,
            )
        )
    # .pdf extension with zip bytes: same in the other direction.
    with pytest.raises(UnsupportedMediaTypeError):
        asyncio.run(
            save_upload(
                make_upload(DOCX_BYTES, filename="sneaky.pdf"),
                upload_dir=str(tmp_path),
                max_bytes=MAX,
            )
        )
    assert remaining_files(tmp_path) == []
