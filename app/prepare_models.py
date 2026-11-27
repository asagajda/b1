"""Explicit local-model preparation and identity resolution.

Usage:
    python -m app.prepare_models           # prepare all local assets, print identity JSON
    python -m app.prepare_models --check   # verify presence only (offline gate)

HF assets (embedding, reranker) resolve through huggingface_hub
snapshot_download; the resolved snapshot directory name is the immutable
revision actually in use. The sparse asset instantiates its FastEmbed model
(downloads into FASTEMBED_CACHE_PATH on first run). ``--check`` performs no
downloads (local_files_only for HF) and exits 1 listing every missing asset —
run it before serving with HF_HUB_OFFLINE=1/TRANSFORMERS_OFFLINE=1. Ollama
provisioning is Compose's job (`ollama pull "$LLM_MODEL"`), not this script's.
No weights are committed to the repository, and cold offline startup is not
promised: prepare once per cache volume.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

ASSETS = ("embedding", "reranker", "sparse")


def _default_snapshot_download(repo_id, revision=None, local_files_only=False, cache_dir=None):
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id,
        revision=revision or None,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )


def _default_sparse_factory(model_name, cache_dir=None):
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)


def _sparse_cache_present(model_name: str) -> bool:
    """Probe the FastEmbed cache for the model WITHOUT constructing it.

    FastEmbed's constructor downloads on a cold cache, so an offline --check
    must never call it: presence is decided by the on-disk snapshot layout
    (``models--<org>--<name>/snapshots/<rev>/`` with content).
    """
    import os

    cache_root = Path(
        os.environ.get("FASTEMBED_CACHE_PATH", Path.home() / ".cache" / "fastembed")
    )
    snapshots = cache_root / f"models--{model_name.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return False
    return any(
        entry.is_dir() and any(entry.iterdir()) for entry in snapshots.iterdir()
    )


def _prepare_hf(
    model: str,
    revision: str,
    *,
    check_only: bool,
    snapshot_download,
) -> dict:
    path = snapshot_download(
        model,
        revision=revision or None,
        local_files_only=check_only,
    )
    # The snapshot directory name IS the resolved immutable revision.
    return {"model": model, "revision": Path(path).name, "present": True}


def resolve_identities(
    cfg=None,
    *,
    check_only: bool = False,
    snapshot_download=None,
    sparse_factory=None,
) -> dict:
    """Prepare (or verify) every local model asset and report identities.

    In check mode nothing is downloaded: HF lookups are local-only and the
    sparse factory is expected to fail for absent caches. Missing assets are
    collected in ``missing`` rather than raised, so the report names all gaps.
    """
    if cfg is None:
        from app.config import settings as cfg
    if snapshot_download is None:
        snapshot_download = _default_snapshot_download
    if sparse_factory is None:
        sparse_factory = _default_sparse_factory

    report = {"check_only": check_only, "assets": {}, "missing": []}

    for name, model, revision in (
        ("embedding", cfg.embedding_model, cfg.embedding_revision),
        ("reranker", cfg.reranker_model, cfg.reranker_revision),
    ):
        try:
            report["assets"][name] = _prepare_hf(
                model,
                revision,
                check_only=check_only,
                snapshot_download=snapshot_download,
            )
        except Exception as exc:
            logger.warning("asset %s unavailable: %s", name, type(exc).__name__)
            report["assets"][name] = {"model": model, "present": False}
            report["missing"].append(name)

    if check_only:
        # Offline gate: probe the cache; never invoke the downloading
        # constructor.
        present = _sparse_cache_present(cfg.sparse_model)
        report["assets"]["sparse"] = {"model": cfg.sparse_model, "present": present}
        if not present:
            report["missing"].append("sparse")
    else:
        try:
            sparse_factory(cfg.sparse_model)
            report["assets"]["sparse"] = {"model": cfg.sparse_model, "present": True}
        except Exception as exc:
            logger.warning("asset sparse unavailable: %s", type(exc).__name__)
            report["assets"]["sparse"] = {"model": cfg.sparse_model, "present": False}
            report["missing"].append("sparse")

    return report


def main(argv=None, *, snapshot_download=None, sparse_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify presence without downloading; exit 1 if anything is missing",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    report = resolve_identities(
        check_only=args.check,
        snapshot_download=snapshot_download,
        sparse_factory=sparse_factory,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["missing"]:
        print(f"missing assets: {', '.join(report['missing'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
