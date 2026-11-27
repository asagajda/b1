"""Model preparation command: identity report + offline check.

Covers prepare_models.resolve_identities / main with injected download fakes
(no network, no real caches): identity shape, revision extraction, check-mode
local_files_only propagation, missing-asset exit codes. Check mode probes the
sparse cache on disk (never the downloading constructor), so tests point
FASTEMBED_CACHE_PATH at a controlled fixture.
"""

import pytest

from app.prepare_models import main, resolve_identities

SNAPSHOT_PATH = "/cache/hub/models--intfloat--multilingual-e5-base/snapshots/abc123def"


@pytest.fixture(autouse=True)
def _sparse_cache(tmp_path, monkeypatch):
    """A controlled FastEmbed cache containing the configured sparse model."""
    snapshot = tmp_path / "models--Qdrant--bm25" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "model.onnx").write_bytes(b"weights")
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
    return tmp_path


class FakeSnapshotDownload:
    def __init__(self, fail_for=()):
        self.calls = []
        self._fail_for = set(fail_for)

    def __call__(self, repo_id, revision=None, local_files_only=False, cache_dir=None):
        self.calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "local_files_only": local_files_only,
            }
        )
        if repo_id in self._fail_for:
            raise RuntimeError("not cached")
        return f"/cache/hub/models--{repo_id.replace('/', '--')}/snapshots/abc123def"


class FakeSparseFactory:
    def __init__(self, fail=False):
        self.calls = []
        self._fail = fail

    def __call__(self, model_name, cache_dir=None):
        self.calls.append({"model_name": model_name, "cache_dir": cache_dir})
        if self._fail:
            raise RuntimeError("not cached")
        return object()


def _cfg(**overrides):
    from app.config import Settings

    return Settings(_env_file=None, **overrides)


def test_resolve_identities_reports_all_assets_with_revisions():
    snapshot = FakeSnapshotDownload()
    sparse = FakeSparseFactory()

    report = resolve_identities(
        _cfg(), snapshot_download=snapshot, sparse_factory=sparse
    )

    assets = report["assets"]
    assert set(assets) == {"embedding", "reranker", "sparse"}
    assert assets["embedding"]["model"] == "intfloat/multilingual-e5-base"
    assert assets["embedding"]["revision"] == "abc123def"  # from snapshot path
    assert assets["reranker"]["model"] == "BAAI/bge-reranker-v2-m3"
    assert assets["sparse"]["model"] == "Qdrant/bm25"
    assert report["missing"] == []
    # Prepare mode downloads (never local-only).
    assert all(c["local_files_only"] is False for c in snapshot.calls)


def test_pinned_embedding_revision_is_requested():
    snapshot = FakeSnapshotDownload()
    cfg = _cfg(EMBEDDING_REVISION="v1.2.3")

    resolve_identities(cfg, snapshot_download=snapshot, sparse_factory=FakeSparseFactory())

    embedding_call = next(
        c for c in snapshot.calls if c["repo_id"] == "intfloat/multilingual-e5-base"
    )
    assert embedding_call["revision"] == "v1.2.3"


def test_check_mode_uses_local_files_only_and_never_downloads():
    snapshot = FakeSnapshotDownload()

    resolve_identities(
        _cfg(), check_only=True, snapshot_download=snapshot, sparse_factory=FakeSparseFactory()
    )

    assert all(c["local_files_only"] is True for c in snapshot.calls)


def test_check_mode_reports_missing_assets():
    snapshot = FakeSnapshotDownload(fail_for={"BAAI/bge-reranker-v2-m3"})

    report = resolve_identities(
        _cfg(), check_only=True, snapshot_download=snapshot, sparse_factory=FakeSparseFactory()
    )

    assert report["missing"] == ["reranker"]
    assert report["assets"]["reranker"]["present"] is False
    assert report["assets"]["embedding"]["present"] is True


def test_main_check_exit_codes(capsys):
    ok = main(
        ["--check"],
        snapshot_download=FakeSnapshotDownload(),
        sparse_factory=FakeSparseFactory(),
    )
    assert ok == 0

    missing = main(
        ["--check"],
        snapshot_download=FakeSnapshotDownload(fail_for={"intfloat/multilingual-e5-base"}),
        sparse_factory=FakeSparseFactory(),
    )
    assert missing == 1

    out = capsys.readouterr().out
    assert "intfloat/multilingual-e5-base" in out  # report names the asset


def test_main_prepare_prints_identity_json(capsys):
    import json

    code = main([], snapshot_download=FakeSnapshotDownload(), sparse_factory=FakeSparseFactory())
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["assets"]["embedding"]["revision"] == "abc123def"
    assert report["check_only"] is False


def test_sparse_failure_marks_asset_missing(tmp_path, monkeypatch):
    # Check mode decides sparsity by the on-disk cache, never by constructing
    # the (downloading) model: an empty cache means missing.
    empty = tmp_path / "empty-cache"
    empty.mkdir()
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(empty))
    report = resolve_identities(
        _cfg(),
        check_only=True,
        snapshot_download=FakeSnapshotDownload(),
        sparse_factory=FakeSparseFactory(fail=True),
    )
    assert report["missing"] == ["sparse"]
