"""Runtime model/dependency identity: pinned revisions and offline checks.

Catches: runtime constructors silently following a mutable tag while
preparation resolved an immutable snapshot, an offline --check that can still
download, and index fingerprints that ignore algorithm version changes.
Constructor spies replace the heavy modules in sys.modules — no torch, no
downloads.
"""

import sys
import types

from app.config import Settings, settings
from app.prepare_models import resolve_identities
from app.services.reranker import Reranker
from app.services.search import EmbeddingService


def _fake_module(monkeypatch, name, attr, value):
    module = types.ModuleType(name)
    setattr(module, attr, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


# === Runtime constructors receive the configured immutable revision ===


def test_runtime_embedding_constructor_passes_configured_revision(monkeypatch):
    captured = {}

    class SpyEmbeddings:
        def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
            captured["model_name"] = model_name
            captured["model_kwargs"] = dict(model_kwargs or {})
            captured["encode_kwargs"] = dict(encode_kwargs or {})

    _fake_module(monkeypatch, "langchain_huggingface", "HuggingFaceEmbeddings", SpyEmbeddings)
    monkeypatch.setattr(settings, "embedding_revision", "rev-embed-1")

    service = EmbeddingService()
    _ = service.model

    assert captured["model_name"] == settings.embedding_model
    assert captured["model_kwargs"]["revision"] == "rev-embed-1"
    assert captured["model_kwargs"]["device"] == settings.device
    assert captured["encode_kwargs"] == {"normalize_embeddings": True}


def test_runtime_embedding_constructor_maps_empty_revision_to_unpinned(monkeypatch):
    captured = {}

    class SpyEmbeddings:
        def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
            captured["model_kwargs"] = dict(model_kwargs or {})

    _fake_module(monkeypatch, "langchain_huggingface", "HuggingFaceEmbeddings", SpyEmbeddings)
    monkeypatch.setattr(settings, "embedding_revision", "")

    _ = EmbeddingService().model

    assert captured["model_kwargs"]["revision"] is None


def test_runtime_reranker_constructor_passes_configured_revision(monkeypatch):
    captured = {}

    class SpyCrossEncoder:
        def __init__(self, model_name, device=None, revision=None):
            captured.update(
                model_name=model_name, device=device, revision=revision
            )

    _fake_module(monkeypatch, "sentence_transformers", "CrossEncoder", SpyCrossEncoder)
    monkeypatch.setattr(settings, "reranker_revision", "rev-rerank-1")

    reranker = Reranker()
    _ = reranker.model

    assert captured["model_name"] == settings.reranker_model
    assert captured["revision"] == "rev-rerank-1"
    assert captured["device"] == settings.device


def test_preparation_and_runtime_request_the_same_revisions(monkeypatch):
    """The revision preparation pins is exactly the revision runtime uses."""
    from app.prepare_models import resolve_identities

    requested = []

    def snapshot(repo_id, revision=None, local_files_only=False, cache_dir=None):
        requested.append((repo_id, revision))
        return f"/cache/hub/models--{repo_id.replace('/', '--')}/snapshots/{revision or 'abc'}"

    cfg = Settings(
        _env_file=None,
        EMBEDDING_REVISION="rev-embed-1",
        RERANKER_REVISION="rev-rerank-1",
    )
    resolve_identities(
        cfg, snapshot_download=snapshot, sparse_factory=lambda *a, **k: object()
    )

    assert ("intfloat/multilingual-e5-base", "rev-embed-1") in requested
    assert ("BAAI/bge-reranker-v2-m3", "rev-rerank-1") in requested

    # Runtime constructors receive the identical configured values.
    captured = {}

    class SpyEmbeddings:
        def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
            captured["embedding"] = dict(model_kwargs or {}).get("revision")

    class SpyCrossEncoder:
        def __init__(self, model_name, device=None, revision=None):
            captured["reranker"] = revision

    _fake_module(monkeypatch, "langchain_huggingface", "HuggingFaceEmbeddings", SpyEmbeddings)
    _fake_module(monkeypatch, "sentence_transformers", "CrossEncoder", SpyCrossEncoder)
    monkeypatch.setattr(settings, "embedding_revision", cfg.embedding_revision)
    monkeypatch.setattr(settings, "reranker_revision", cfg.reranker_revision)

    _ = EmbeddingService().model
    _ = Reranker().model

    assert captured == {"embedding": "rev-embed-1", "reranker": "rev-rerank-1"}


# === Offline --check cannot invoke a downloading constructor ===


class _Snapshot:
    def __call__(self, repo_id, revision=None, local_files_only=False, cache_dir=None):
        assert local_files_only is True, "check mode must be local-only"
        return f"/cache/hub/models--{repo_id.replace('/', '--')}/snapshots/abc123"


def _sparse_cache(root, model="Qdrant/bm25"):
    snapshot = root / f"models--{model.replace('/', '--')}" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "model.onnx").write_bytes(b"weights")
    return root


def test_check_mode_probes_sparse_cache_without_constructing(tmp_path, monkeypatch):
    cache = _sparse_cache(tmp_path / "cache")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(cache))

    def forbidden_factory(*args, **kwargs):
        raise AssertionError("check mode must not construct the sparse model")

    report = resolve_identities(
        Settings(_env_file=None),
        check_only=True,
        snapshot_download=_Snapshot(),
        sparse_factory=forbidden_factory,
    )

    assert report["assets"]["sparse"]["present"] is True
    assert report["missing"] == []


def test_check_mode_reports_missing_sparse_cache_without_constructing(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(empty))

    def forbidden_factory(*args, **kwargs):
        raise AssertionError("check mode must not construct the sparse model")

    report = resolve_identities(
        Settings(_env_file=None),
        check_only=True,
        snapshot_download=_Snapshot(),
        sparse_factory=forbidden_factory,
    )

    assert report["assets"]["sparse"]["present"] is False
    assert "sparse" in report["missing"]


def test_prepare_mode_still_constructs_the_sparse_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
    calls = []

    report = resolve_identities(
        Settings(_env_file=None),
        check_only=False,
        snapshot_download=_Snapshot(),
        sparse_factory=lambda *a, **k: calls.append(1) or object(),
    )

    assert calls == [1]
    assert report["assets"]["sparse"]["present"] is True


# === Algorithm versions are part of the index fingerprint ===


def test_algorithm_version_changes_alter_the_index_fingerprint():
    from app.services.fingerprint import compute_index_fingerprint

    base = compute_index_fingerprint(
        settings=settings,
        embedding_dimension=settings.embedding_dim,
        tool_identities={"libreoffice": "lo", "tesseract": "tes"},
        algorithm_versions={"chunker": "v1", "sparse": "v1"},
    )
    for key in ("chunker", "sparse"):
        changed = compute_index_fingerprint(
            settings=settings,
            embedding_dimension=settings.embedding_dim,
            tool_identities={"libreoffice": "lo", "tesseract": "tes"},
            algorithm_versions={**{"chunker": "v1", "sparse": "v1"}, key: "v2"},
        )
        assert changed != base, f"{key} algorithm version must affect the fingerprint"


def test_current_fingerprint_includes_module_algorithm_versions():
    from app.services import chunker, sparse_encoder
    from app.services.fingerprint import compute_index_fingerprint, get_current_index_fingerprint
    from app.services.ingestion import resolve_tool_identities

    assert isinstance(chunker.CHUNKER_ALGORITHM_VERSION, str)
    assert isinstance(sparse_encoder.SPARSE_ALGORITHM_VERSION, str)
    expected = compute_index_fingerprint(
        settings=settings,
        embedding_dimension=settings.embedding_dim,
        tool_identities=resolve_tool_identities(),
        algorithm_versions={
            "chunker": chunker.CHUNKER_ALGORITHM_VERSION,
            "sparse": sparse_encoder.SPARSE_ALGORITHM_VERSION,
        },
    )
    get_current_index_fingerprint.cache_clear()
    try:
        assert get_current_index_fingerprint() == expected
    finally:
        get_current_index_fingerprint.cache_clear()
