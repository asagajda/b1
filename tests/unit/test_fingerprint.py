"""Unit tests for canonical identity functions (index/request fingerprints, titles, keys).

These pin the exact canonicalization contract: any drift in what goes into the
index fingerprint silently invalidates (or fails to invalidate) persisted
vectors, so each input is tested for sensitivity or deliberate insensitivity.
"""

import hashlib
import json
import unicodedata
from types import SimpleNamespace

import pytest

from app.services.fingerprint import (
    compute_index_fingerprint,
    compute_request_fingerprint,
    hash_idempotency_key,
    resolve_title,
)


def _settings_ns(**overrides) -> SimpleNamespace:
    """Settings stub carrying every fingerprint-relevant field (plus decoys)."""
    base = dict(
        chunk_size=1000,
        chunk_overlap=200,
        embedding_model="intfloat/multilingual-e5-base",
        embedding_revision="",
        sparse_model="Qdrant/bm25",
        sparse_language="russian",
        sparse_idf_modifier=True,
        bm25_k1=1.5,
        bm25_b=0.75,
        ocr_enabled=True,
        ocr_dpi=300,
        ocr_languages="rus+eng",
        # Non-index decoys: changing these must NOT change the fingerprint.
        llm_model="qwen2.5:7b",
        reranker_model="BAAI/bge-reranker-v2-m3",
        fusion_method="rrf",
        dense_search_limit=50,
        sparse_search_limit=50,
        ocr_page_timeout_seconds=30,
        docx_convert_timeout_seconds=120,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


# Deterministic resolved-identity fixture (shape probed from the real tools:
# "LibreOffice 25.2.3.2 520(Build:2)", "tesseract 5.5.0").
TOOLS = {"libreoffice": "LibreOffice 25.2.3.2", "tesseract": "tesseract 5.5.0"}

# Deterministic algorithm-identity fixture.
ALGORITHMS = {"chunker": "offset-exact-v1", "sparse": "fastembed-bm25-v1"}


def _fp(settings, dimension=768, tools=None, algorithms=None):
    return compute_index_fingerprint(
        settings=settings,
        embedding_dimension=dimension,
        tool_identities=TOOLS if tools is None else tools,
        algorithm_versions=ALGORITHMS if algorithms is None else algorithms,
    )


def test_fingerprint_deterministic_and_matches_canonical_json():
    settings = _settings_ns()
    expected_payload = {
        "schema": 1,
        "normalization": "nfc-newlines-v1",
        "parser": "pymupdf-page-text-v1",
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "chunker_algorithm": "offset-exact-v1",
        "embedding_model": "intfloat/multilingual-e5-base",
        "embedding_revision": "",
        "embedding_dimension": 768,
        "sparse_model": "Qdrant/bm25",
        "sparse_language": "russian",
        "sparse_algorithm": "fastembed-bm25-v1",
        "sparse_idf_modifier": True,
        "bm25_k1": 1.5,
        "bm25_b": 0.75,
        "docx_converter": "LibreOffice 25.2.3.2",
        "ocr_enabled": True,
        "ocr_engine": "tesseract 5.5.0",
        "ocr_languages": "eng+rus",
        "ocr_dpi": 300,
    }
    expected = hashlib.sha256(
        json.dumps(expected_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert _fp(settings) == expected
    # Deterministic across calls
    assert _fp(settings) == expected


@pytest.mark.parametrize("field,value", [("chunk_size", 800), ("chunk_overlap", 100)])
def test_chunk_settings_change_fingerprint(field, value):
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(**{field: value}))
    assert changed != base


@pytest.mark.parametrize(
    "field,value",
    [
        ("embedding_model", "intfloat/multilingual-e5-large"),
        ("embedding_revision", "abc123"),
    ],
)
def test_embedding_identity_changes_fingerprint(field, value):
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(**{field: value}))
    assert changed != base


def test_embedding_dimension_changes_fingerprint():
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(), dimension=1024)
    assert changed != base


@pytest.mark.parametrize(
    "field,value",
    [
        ("sparse_model", "Qdrant/minicoil-v1"),
        ("sparse_language", "english"),
        ("sparse_idf_modifier", False),
        ("bm25_k1", 2.0),
        ("bm25_b", 0.5),
    ],
)
def test_sparse_settings_change_fingerprint(field, value):
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(**{field: value}))
    assert changed != base


@pytest.mark.parametrize(
    "field,value",
    [
        ("llm_model", "qwen2.5:14b"),
        ("reranker_model", "BAAI/bge-reranker-base"),
        ("fusion_method", "dbsf"),
        ("dense_search_limit", 100),
        ("sparse_search_limit", 25),
        # Operational timeouts fail documents; they never change produced text.
        ("ocr_page_timeout_seconds", 90),
        ("docx_convert_timeout_seconds", 300),
    ],
)
def test_non_index_settings_do_not_change_fingerprint(field, value):
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(**{field: value}))
    assert changed == base


def test_resolved_converter_version_changes_fingerprint():
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(), tools={**TOOLS, "libreoffice": "LibreOffice 24.8.1.2"})
    assert changed != base


def test_resolved_ocr_engine_revision_changes_fingerprint():
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(), tools={**TOOLS, "tesseract": "tesseract 5.3.4"})
    assert changed != base


@pytest.mark.parametrize(
    "field,value",
    [
        ("ocr_enabled", False),
        ("ocr_dpi", 200),
        ("ocr_languages", "eng"),
    ],
)
def test_ocr_settings_change_fingerprint(field, value):
    base = _fp(_settings_ns())
    changed = _fp(_settings_ns(**{field: value}))
    assert changed != base


def test_ocr_languages_order_is_normalized():
    base = _fp(_settings_ns(ocr_languages="rus+eng"))
    reordered = _fp(_settings_ns(ocr_languages="eng+rus"))
    assert reordered == base


def test_request_fingerprint_stable_and_sensitive_to_each_input():
    base_kwargs = dict(
        source_sha256="a" * 64,
        title="Contract",
        index_fingerprint="f" * 64,
    )
    base = compute_request_fingerprint(**base_kwargs)
    assert compute_request_fingerprint(**base_kwargs) == base
    for field, value in [
        ("source_sha256", "b" * 64),
        ("title", "Other"),
        ("index_fingerprint", "e" * 64),
    ]:
        assert compute_request_fingerprint(**{**base_kwargs, field: value}) != base


def test_resolve_title_nfc_and_whitespace_collapse():
    decomposed = "Café   \n Report"  # e + combining acute, messy whitespace
    resolved = resolve_title(form_title=decomposed, original_filename=None)
    assert resolved == "Café Report"
    assert unicodedata.is_normalized("NFC", resolved)


@pytest.mark.parametrize("blank", [None, "", "   ", "\n\t "])
def test_resolve_title_blank_falls_back_to_filename_stem(blank):
    assert resolve_title(form_title=blank, original_filename="annual report.pdf") == "annual report"


def test_resolve_title_no_filename_uses_default():
    assert resolve_title(form_title=None, original_filename=None) == "Untitled document"
    assert resolve_title(form_title="  ", original_filename="") == "Untitled document"


def test_resolve_title_capped_at_200_chars():
    resolved = resolve_title(form_title="x" * 500, original_filename=None)
    assert len(resolved) == 200
    resolved = resolve_title(form_title=None, original_filename="y" * 500 + ".pdf")
    assert len(resolved) == 200


def test_hash_idempotency_key_is_sha256_hex_without_raw_key():
    raw = "my-secret-key-123"
    hashed = hash_idempotency_key(raw)
    assert hashed == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert raw not in hashed
    assert len(hashed) == 64
