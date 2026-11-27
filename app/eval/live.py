"""Live wiring for the frozen-eval CLI: real API, Qdrant, Redis, and models.

Only this module touches the real stack; everything it calls in
app.eval.runner is unit-tested with fakes. The retrieval path constructs no
chat model. Canonical-source verification reads the eval stack's own job
records and uploads volume — never the dev stack's. Provenance: fixture
source hashes, per-document accepted index fingerprints, the evaluated git
tree, and a source-content hash are recorded; reused fixtures that drifted
from current source bytes or configuration fail the run early.
"""

import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.eval.config import settings as eval_settings
from app.eval.dataset import dataset_sha256, load_dataset
from app.eval.fixtures import generate_fixtures
from app.eval.runner import (
    FixtureError,
    build_report,
    ensure_fixtures,
    run_qa,
    run_retrieval,
    run_smoke,
)


class HttpApiClient:
    """Minimal public-API client for the eval stack."""

    def __init__(self, base_url: str, timeout: float):
        self._client = httpx.Client(base_url=base_url, timeout=timeout)

    def upload(self, *, path, title, idempotency_key):
        with open(path, "rb") as f:
            response = self._client.post(
                "/documents",
                files={"file": (Path(path).name, f, "application/pdf")},
                data={"title": title},
                headers={"Idempotency-Key": idempotency_key},
            )
        response.raise_for_status()
        return response.json()

    def document_status(self, doc_id):
        response = self._client.get(f"/documents/{doc_id}")
        response.raise_for_status()
        return response.json()

    def ask(self, *, doc_id, question, debug=False):
        response = self._client.post(
            f"/questions/{doc_id}/ask", json={"question": question, "debug": debug}
        )
        body = response.json() if response.content else {}
        return response.status_code, body

    def ask_raw(self, *, doc_id, payload):
        response = self._client.post(f"/questions/{doc_id}/ask", json=payload)
        return response.status_code, (response.json() if response.content else {})


def _revision() -> str:
    if os.environ.get("GIT_REVISION"):
        return os.environ["GIT_REVISION"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _source_tree() -> str | None:
    """The evaluated git tree (HEAD^{tree}); env override for containers."""
    if os.environ.get("GIT_TREE"):
        return os.environ["GIT_TREE"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD^{tree}"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None


def _dirty() -> bool:
    if os.environ.get("GIT_DIRTY"):
        return os.environ["GIT_DIRTY"].lower() == "true"
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        )
        return bool(result.stdout.strip())
    except Exception:
        return True  # unknown tree state is reported dirty, never clean


def _source_content_hash() -> str:
    """SHA-256 over the actual evaluated source content (app/ tree).

    A dirty tree is labeled non-release precisely because HEAD does not
    identify the code; this hash does. Computed from the files on disk, so
    it works inside containers without a .git directory.
    """
    root = Path(__file__).resolve().parent.parent  # the app/ package
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _fixture_provenance(fixtures: dict) -> dict:
    """Per-fixture source identity: path plus SHA-256 of the exact bytes."""
    return {
        fixture_id: {
            "path": str(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
        for fixture_id, path in fixtures.items()
    }


def _document_provenance(job_store, doc_ids: dict) -> dict:
    """Per-document accepted index fingerprint from the eval stack's records."""
    documents = {}
    for fixture_id, doc_id in doc_ids.items():
        record = job_store.get_document(doc_id) or {}
        documents[fixture_id] = {
            "doc_id": doc_id,
            "accepted_run_id": record.get("accepted_run_id") or None,
            "index_fingerprint": record.get("index_fingerprint") or None,
            "source_sha256": record.get("source_sha256") or None,
        }
    return documents


def _fail_on_fixture_drift(job_store, fixtures: dict, doc_ids: dict) -> None:
    """Fail early when a reused fixture differs from current bytes/config.

    A replayed upload returns the ORIGINAL document; if the fixture file on
    disk no longer matches the indexed source bytes, or the indexed
    fingerprint no longer matches the current configuration, every later
    measurement would describe a different setup than the report claims.
    """
    from app.services.fingerprint import get_current_index_fingerprint

    current_fingerprint = get_current_index_fingerprint()
    for fixture_id, doc_id in doc_ids.items():
        record = job_store.get_document(doc_id) or {}
        source_hash = hashlib.sha256(Path(fixtures[fixture_id]).read_bytes()).hexdigest()
        if record.get("source_sha256") != source_hash:
            raise FixtureError(
                f"fixture {fixture_id}: indexed source bytes differ from the "
                f"current file; re-index before evaluating"
            )
        if record.get("index_fingerprint") != current_fingerprint:
            raise FixtureError(
                f"fixture {fixture_id}: indexed configuration fingerprint "
                f"differs from the current configuration; re-index before "
                f"evaluating"
            )


def _settings_snapshot() -> dict:
    from app.config import settings

    return {
        "fusion_method": settings.fusion_method,
        "dense_search_limit": settings.dense_search_limit,
        "sparse_search_limit": settings.sparse_search_limit,
        "reranker_top_k": settings.reranker_top_k,
        "reranker_output_k": settings.reranker_output_k,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "llm_num_ctx": settings.llm_num_ctx,
        "llm_max_tokens": settings.llm_max_tokens,
        "context_safety_tokens": settings.context_safety_tokens,
        "llm_provider": settings.llm_provider,
    }


def _models() -> dict:
    from app.config import settings

    return {
        "embedding": settings.embedding_model,
        "embedding_revision": getattr(settings, "embedding_revision", None),
        "sparse": settings.sparse_model,
        "reranker": settings.reranker_model,
        "reranker_revision": getattr(settings, "reranker_revision", None),
        "llm": settings.llm_model,
    }


def _payload_lookup(store, job_store):
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    def payload_for(doc_id, chunk_index):
        record = job_store.get_document(doc_id) or {}
        run_id = record.get("accepted_run_id") or ""
        result = store.client.scroll(
            collection_name=store.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                    FieldCondition(key="run_id", match=MatchValue(value=run_id)),
                    FieldCondition(key="chunk_index", match=MatchValue(value=chunk_index)),
                ]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        points = result[0]
        return dict(points[0].payload) if points else None

    return payload_for


def _sibling_text_lookup(store):
    """Cross-document check: does this text exist in ANOTHER document's chunk?"""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    def sibling_has_text(doc_id, chunk_index, text):
        result = store.client.scroll(
            collection_name=store.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="chunk_index", match=MatchValue(value=chunk_index)),
                ],
                must_not=[
                    FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                ],
            ),
            limit=20,
            with_payload=["text"],
            with_vectors=False,
        )
        return any((p.payload or {}).get("text") == text for p in result[0])

    return sibling_has_text


def _canonical_text_lookup(job_store):
    def canonical_text_for(doc_id):
        record = job_store.get_document(doc_id) or {}
        path = record.get("canonical_text_path") or ""
        return Path(path).read_text(encoding="utf-8")

    return canonical_text_for


def _branch_texts(store):
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from app.config import settings

    def branch_texts(doc_id, run_id, dense_query, sparse_query):
        doc_filter = Filter(
            must=[
                FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
                FieldCondition(key="run_id", match=MatchValue(value=run_id)),
            ]
        )
        out = {}
        for name, query, limit in (
            ("dense", dense_query, settings.dense_search_limit),
            ("sparse", sparse_query, settings.sparse_search_limit),
        ):
            result = store.client.query_points(
                collection_name=store.collection,
                query=query,
                using=name,
                limit=limit,
                query_filter=doc_filter,
                with_payload=["text"],
                with_vectors=False,
            )
            out[name] = [(p.payload or {}).get("text", "") for p in result.points]
        return out

    return branch_texts


def _index_fingerprint(store) -> str | None:
    result = store.client.scroll(
        collection_name=store.collection,
        limit=1,
        with_payload=["index_fingerprint"],
        with_vectors=False,
    )
    points = result[0]
    if not points:
        return None
    return (points[0].payload or {}).get("index_fingerprint")


def run_command(command: str, *, dataset: str, api_url: str | None = None) -> dict:
    cases = load_dataset(dataset)
    fixtures = generate_fixtures(
        Path(eval_settings.eval_output_dir) / "fixtures",
        wb_rer_path=os.environ.get("EVAL_WB_RER_PATH", "wb-rer-35-2016-ru.pdf"),
    )
    api = HttpApiClient(
        api_url or eval_settings.eval_api_url,
        eval_settings.eval_request_timeout_seconds,
    )

    store = None
    documents: dict = {}
    if command == "smoke":
        results = run_smoke(api, fixtures, cases)
    else:
        doc_ids = ensure_fixtures(api, fixtures)
        from app.services.job_store import JobStore
        from app.services.vector_store import VectorStore

        store = VectorStore(
            url=eval_settings.eval_qdrant_url,
            collection=eval_settings.eval_qdrant_collection,
        )
        job_store = JobStore(redis_url=eval_settings.eval_redis_url)
        _fail_on_fixture_drift(job_store, fixtures, doc_ids)
        documents = _document_provenance(job_store, doc_ids)

        if command == "retrieval":
            from app.services.reranker import reranker
            from app.services.search import embedding_service
            from app.services.sparse_encoder import sparse_encoder

            results = run_retrieval(
                cases,
                doc_ids,
                store=store,
                embedder=embedding_service,
                sparse=sparse_encoder,
                ranker=reranker,
                branch_texts=_branch_texts(store),
                run_id_for=lambda doc_id: (job_store.get_document(doc_id) or {}).get(
                    "accepted_run_id", ""
                ),
            )
        elif command == "qa":
            results = run_qa(
                cases,
                doc_ids,
                api=api,
                payload_for=_payload_lookup(store, job_store),
                canonical_text_for=_canonical_text_lookup(job_store),
                sibling_has_text=_sibling_text_lookup(store),
            )
        else:
            raise ValueError(f"unknown command {command!r}")

    return build_report(
        command=command,
        dataset_path=dataset,
        dataset_hash=dataset_sha256(dataset),
        results=results,
        models=_models(),
        index_fingerprint=_index_fingerprint(store) if store is not None else None,
        settings_snapshot=_settings_snapshot(),
        revision=_revision(),
        dirty=_dirty(),
        created_at=datetime.now(timezone.utc).isoformat(),
        fixtures=_fixture_provenance(fixtures),
        documents=documents,
        source_tree=_source_tree(),
        source_content_sha256=_source_content_hash(),
    )
