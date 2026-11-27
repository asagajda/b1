"""Streamed upload storage: size limits, signature checks, atomic server paths.

The client-supplied filename is metadata only; it never becomes a path.
"""

import hashlib
import os
import unicodedata
import uuid
from dataclasses import dataclass

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.errors import EmptyUploadError, UnsupportedMediaTypeError, UploadTooLargeError

UPLOAD_READ_CHUNK = 1024 * 1024  # 1 MiB
PDF_SIGNATURE = b"%PDF-"
DOCX_SIGNATURE = b"PK\x03\x04"  # zip local file header; a DOCX is a zip container
SIGNATURE_WINDOW = 1024  # PDF 32000-1: the header may follow up to 1024 leading bytes
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/octet-stream",
    "binary/octet-stream",
    None,
}


@dataclass(frozen=True)
class StoredUpload:
    path: str
    sha256: str
    size_bytes: int
    original_filename: str
    content_type: str | None


def _clean_filename(filename: str | None) -> str:
    """Normalize the client filename for metadata use only (never a path)."""
    if not filename:
        return ""
    cleaned = unicodedata.normalize("NFC", filename)
    cleaned = " ".join(cleaned.split())
    return cleaned[:255]


def _check_extension(filename: str | None) -> str:
    """Return the normalized (lowercase) extension or raise 415."""
    extension = os.path.splitext(filename or "")[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedMediaTypeError(
            f"Unsupported file extension {extension!r}; only PDF and DOCX files are accepted"
        )
    return extension


def _check_content_type(content_type: str | None) -> None:
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            f"Unsupported content type {content_type!r}; only PDF and DOCX files are accepted"
        )


def _signature_matches(extension: str, header: bytes) -> bool:
    """Per-extension magic check; the declared extension decides the rule."""
    if extension == ".docx":
        # A zip (DOCX) must begin with a local file header at offset 0.
        return header.startswith(DOCX_SIGNATURE)
    return PDF_SIGNATURE in header


async def save_upload(upload: UploadFile, *, upload_dir: str, max_bytes: int) -> StoredUpload:
    """Stream an upload to a server-generated path with limits and signature checks.

    Writes to a temporary file in the target directory and atomically renames it
    into place only after every check passes. On any failure only the temporary
    file is removed; the final path is never created.
    """
    extension = _check_extension(upload.filename)
    _check_content_type(upload.content_type)
    original_filename = _clean_filename(upload.filename)

    os.makedirs(upload_dir, exist_ok=True)
    tmp_path = os.path.join(upload_dir, f".upload-{uuid.uuid4().hex}.tmp")
    final_path = os.path.join(upload_dir, f"{uuid.uuid4()}{extension}")

    hasher = hashlib.sha256()
    header = bytearray()
    total = 0
    try:
        with open(tmp_path, "wb") as tmp:
            while True:
                chunk = await upload.read(UPLOAD_READ_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise UploadTooLargeError(
                        f"Upload exceeds the {max_bytes}-byte limit"
                    )
                hasher.update(chunk)
                if len(header) < SIGNATURE_WINDOW:
                    header.extend(chunk[: SIGNATURE_WINDOW - len(header)])
                await run_in_threadpool(tmp.write, chunk)

        if total == 0:
            raise EmptyUploadError()
        if not _signature_matches(extension, bytes(header)):
            raise UnsupportedMediaTypeError(
                f"File content does not match the {extension} signature"
            )

        await run_in_threadpool(os.replace, tmp_path, final_path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return StoredUpload(
        path=final_path,
        sha256=hasher.hexdigest(),
        size_bytes=total,
        original_filename=original_filename,
        content_type=upload.content_type,
    )
