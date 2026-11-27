"""Canonical identity functions: index fingerprint, request fingerprint, titles, keys.

The index fingerprint captures every setting that changes persisted vectors or
source/chunk identity — including the resolved DOCX-converter and OCR engine
identities and OCR settings, because they change the canonical text itself.
Chat/reranker/fusion/query settings and operational timeouts are deliberately
excluded: they belong in diagnostics and evaluation manifests, not in index
compatibility decisions.
"""

import hashlib
import json
import unicodedata
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

DEFAULT_TITLE = "Untitled document"
MAX_TITLE_LENGTH = 200


def _canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_index_fingerprint(
    *,
    settings,
    embedding_dimension: int,
    tool_identities: Mapping[str, str],
    algorithm_versions: Mapping[str, str],
) -> str:
    """SHA-256 over canonical JSON of index-relevant settings.

    ``tool_identities`` carries the resolved converter/OCR engine versions
    (keys ``libreoffice``/``tesseract``); ``algorithm_versions`` carries the
    chunking/sparse algorithm identities (keys ``chunker``/``sparse``) so an
    algorithm change invalidates old vectors exactly like a model change.
    Callers resolve both from the environment/modules so tests can pin
    deterministic identities. OCR languages are order-normalized:
    "rus+eng" and "eng+rus" identify the same index.
    """
    payload = {
        "schema": 1,
        "normalization": "nfc-newlines-v1",
        "parser": "pymupdf-page-text-v1",
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "chunker_algorithm": algorithm_versions["chunker"],
        "embedding_model": settings.embedding_model,
        "embedding_revision": settings.embedding_revision,
        "embedding_dimension": embedding_dimension,
        "sparse_model": settings.sparse_model,
        "sparse_language": settings.sparse_language,
        "sparse_algorithm": algorithm_versions["sparse"],
        "sparse_idf_modifier": settings.sparse_idf_modifier,
        "bm25_k1": settings.bm25_k1,
        "bm25_b": settings.bm25_b,
        "docx_converter": tool_identities["libreoffice"],
        "ocr_enabled": settings.ocr_enabled,
        "ocr_engine": tool_identities["tesseract"],
        "ocr_languages": "+".join(sorted(settings.ocr_languages.split("+"))),
        "ocr_dpi": settings.ocr_dpi,
    }
    return _canonical_sha256(payload)


def compute_request_fingerprint(*, source_sha256: str, title: str, index_fingerprint: str) -> str:
    """SHA-256 over canonical JSON of the upload identity triple."""
    return _canonical_sha256(
        {
            "source_sha256": source_sha256,
            "title": title,
            "index_fingerprint": index_fingerprint,
        }
    )


def hash_idempotency_key(raw_key: str) -> str:
    """Hash a client-supplied Idempotency-Key for use inside Redis keys."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _clean_title(raw: str) -> str:
    """NFC-normalize and collapse all whitespace runs to single spaces."""
    return " ".join(unicodedata.normalize("NFC", raw).split())


def resolve_title(*, form_title: str | None, original_filename: str | None) -> str:
    """Resolve the document title: NFC, whitespace-collapsed, bounded.

    Order: nonblank multipart title → basename stem of the original filename →
    the fixed default. The result is capped at 200 characters.
    """
    title = _clean_title(form_title) if form_title else ""
    if not title and original_filename:
        title = _clean_title(Path(original_filename).stem)
    if not title:
        title = DEFAULT_TITLE
    return title[:MAX_TITLE_LENGTH]


@lru_cache(maxsize=1)
def get_current_index_fingerprint() -> str:
    """Cached runtime accessor over the process settings singleton."""
    from app.config import settings
    from app.services.chunker import CHUNKER_ALGORITHM_VERSION
    from app.services.ingestion import resolve_tool_identities
    from app.services.sparse_encoder import SPARSE_ALGORITHM_VERSION

    return compute_index_fingerprint(
        settings=settings,
        embedding_dimension=settings.embedding_dim,
        tool_identities=resolve_tool_identities(),
        algorithm_versions={
            "chunker": CHUNKER_ALGORITHM_VERSION,
            "sparse": SPARSE_ALGORITHM_VERSION,
        },
    )
