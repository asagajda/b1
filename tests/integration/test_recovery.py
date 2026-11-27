"""Run publication and single-worker startup recovery against real stores.

Catches: partial indexes becoming queryable, count-mismatch publication,
lost work after a crash (mid-run, persist-before-publish, unsubmitted queue),
duplicate broker delivery re-indexing, requeue loops without an attempt bound,
recovery damaging a neighboring document, and startup that hides collection
initialization exhaustion behind a "will retry" log instead of failing.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from qdrant_client.models import SparseVector

from app.api.errors import (
    DocumentNotFoundError,
    DocumentNotReadyError,
    IndexConfigChangedError,
    ReindexRequiredError,
)
from app.config import settings
from app.services.job_store import (
    ERR_INDEX_COUNT_MISMATCH,
    ERR_RUN_ATTEMPTS_EXHAUSTED,
    ERR_RUN_SUPERSEDED,
    MAX_INDEX_ATTEMPTS,
    RUN_PERSISTED,
    RUN_PUBLISHED,
    RUN_RUNNING,
)
from app.tasks.indexing import recover_interrupted_runs, run_indexing
from tests.helpers.pdfgen import make_pdf

pytestmark = pytest.mark.integration

DIM = settings.embedding_dim
PAGE_ONE = "Alpha contract clause about payment terms within thirty days."
PAGE_TWO = "Beta annex describing delivery schedule and penalties for delay."


def fake_dense(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i, _ in enumerate(texts):
        vec = [0.0] * DIM
        vec[i % DIM] = 1.0
        vectors.append(vec)
    return vectors


def fake_sparse(texts: list[str]) -> list[SparseVector]:
    return [SparseVector(indices=[i + 1], values=[1.0]) for i, _ in enumerate(texts)]


class SubmitRecorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *, task_id, doc_id, run_id, file_path, title):
        self.calls.append(
            {"task_id": task_id, "doc_id": doc_id, "run_id": run_id, "file_path": file_path}
        )


def _ids():
    return str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())


def _make_doc(job_store, tmp_path, *, doc_id=None, title="Doc"):
    """Create document + first-run records backed by a real two-page PDF."""
    doc_id = doc_id or str(uuid.uuid4())
    run_id, task_id, _ = _ids()
    pdf_path = str(make_pdf(tmp_path / f"{doc_id}.pdf", [PAGE_ONE, PAGE_TWO]))
    job_store.create_document(
        doc_id=doc_id,
        title=title,
        file_path=pdf_path,
        file_size=1234,
        source_sha256="a" * 64,
        index_fingerprint="f" * 64,
        task_id=task_id,
        run_id=run_id,
        normalized_pdf_path=pdf_path,
        canonical_text_path=str(tmp_path / f"{doc_id}.canonical.txt"),
    )
    job_store.create_run(run_id=run_id, doc_id=doc_id, attempt=1, task_id=task_id)
    return doc_id, run_id, task_id, pdf_path


def _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path, title="Doc"):
    return run_indexing(
        doc_id=doc_id,
        run_id=run_id,
        file_path=pdf_path,
        title=title,
        job_store=job_store,
        vector_store=vector_store,
        embed_dense=fake_dense,
        embed_sparse=fake_sparse,
        canonical_text_path=str(tmp_path / f"{doc_id}.canonical.txt"),
    )


def _publish_doc(job_store, vector_store, tmp_path, title="Neighbor"):
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path, title=title)
    result = _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path, title)
    assert result["status"] == "completed"
    return doc_id, run_id


def test_run_indexing_publishes_only_after_count_verification(job_store, vector_store, tmp_path):
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path)

    result = _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path)

    assert result["status"] == "completed"
    doc = job_store.get_document(doc_id)
    run = job_store.get_run(run_id)
    expected = int(run["expected_chunk_count"])
    assert expected >= 1
    assert run["status"] == RUN_PUBLISHED
    assert doc["status"] == "completed"
    assert doc["accepted_run_id"] == run_id
    assert int(doc["num_chunks"]) == expected
    assert vector_store.count_run_points(doc_id=doc_id, run_id=run_id) == expected

    # Payload provenance on a real point
    points, _ = vector_store.client.scroll(
        collection_name=vector_store.collection, limit=1, with_payload=True
    )
    payload = points[0].payload
    assert payload["run_id"] == run_id
    assert payload["source_sha256"] == "a" * 64
    assert payload["index_fingerprint"] == "f" * 64
    assert payload["ocr_used"] is False
    # Canonical text artifact persisted
    assert (tmp_path / f"{doc_id}.canonical.txt").exists()


def test_count_mismatch_is_not_publishable_and_is_cleaned(
    job_store, vector_store, tmp_path, monkeypatch
):
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path)
    monkeypatch.setattr(vector_store, "count_run_points", lambda **kwargs: 9999)

    with pytest.raises(Exception, match="(?i)count|expected"):
        _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path)

    doc = job_store.get_document(doc_id)
    run = job_store.get_run(run_id)
    assert run["status"] == "failed"
    assert run["error_code"] == ERR_INDEX_COUNT_MISMATCH
    assert doc["status"] == "failed"
    assert doc.get("accepted_run_id", "") == ""
    # Partial points removed (call the real method, unpatched on the class).
    real_count = type(vector_store).count_run_points(
        vector_store, doc_id=doc_id, run_id=run_id
    )
    assert real_count == 0


def test_crash_after_first_batch_is_requeued_and_neighbor_survives(
    job_store, vector_store, tmp_path
):
    neighbor_id, neighbor_run = _publish_doc(job_store, vector_store, tmp_path)
    neighbor_count = vector_store.count_run_points(doc_id=neighbor_id, run_id=neighbor_run)

    # Crashed doc: run stuck in "running" with one partial batch persisted.
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path, title="Crashed")
    job_store.update_run(run_id, status=RUN_RUNNING, expected_chunk_count="5")
    job_store.update_document(doc_id, status="processing")
    vector_store.upsert_run_chunks(
        doc_id=doc_id,
        run_id=run_id,
        chunks=[
            {
                "doc_id": doc_id, "doc_title": "Crashed", "chunk_index": 0,
                "page_from": 1, "page_to": 1, "section": "", "text": "partial",
                "char_start": 0, "char_end": 7,
            }
        ],
        dense_vectors=fake_dense(["partial"]),
        sparse_vectors=fake_sparse(["partial"]),
        source_sha256="a" * 64,
        index_fingerprint="f" * 64,
    )

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["requeued"] == [doc_id]
    old_run = job_store.get_run(run_id)
    assert old_run["status"] == "failed"
    assert old_run["error_code"] == ERR_RUN_SUPERSEDED
    assert vector_store.count_run_points(doc_id=doc_id, run_id=run_id) == 0

    doc = job_store.get_document(doc_id)
    new_run_id = doc["current_run_id"]
    assert new_run_id != run_id
    assert doc["status"] == "pending"
    new_run = job_store.get_run(new_run_id)
    assert new_run["attempt"] == "2"
    assert submit.calls == [
        {
            "task_id": new_run["task_id"],
            "doc_id": doc_id,
            "run_id": new_run_id,
            "file_path": pdf_path,
        }
    ]

    # Neighbor untouched
    neighbor = job_store.get_document(neighbor_id)
    assert neighbor["accepted_run_id"] == neighbor_run
    assert neighbor["status"] == "completed"
    assert (
        vector_store.count_run_points(doc_id=neighbor_id, run_id=neighbor_run)
        == neighbor_count
    )

    # Executing the requeued run completes the document.
    result = _execute_run(job_store, vector_store, tmp_path, doc_id, new_run_id, pdf_path, "Crashed")
    assert result["status"] == "completed"
    assert job_store.get_document(doc_id)["accepted_run_id"] == new_run_id


def test_persisted_run_is_published_without_reindexing(job_store, vector_store, tmp_path):
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path)
    # Simulate: points fully written and verified, crash before publish.
    result = _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path)
    assert result["status"] == "completed"
    # Rewind the publication half only.
    job_store.update_run(run_id, status=RUN_PERSISTED)
    job_store.update_document(doc_id, accepted_run_id="", status="processing")

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["published"] == [doc_id]
    assert submit.calls == [], "a verified persisted run must not be re-indexed"
    doc = job_store.get_document(doc_id)
    assert doc["accepted_run_id"] == run_id
    assert doc["status"] == "completed"
    assert job_store.get_run(run_id)["status"] == RUN_PUBLISHED


def test_persisted_run_with_count_mismatch_is_cleaned_and_requeued(
    job_store, vector_store, tmp_path
):
    doc_id, run_id, _, _ = _make_doc(job_store, tmp_path)
    job_store.update_run(run_id, status=RUN_PERSISTED, expected_chunk_count="7")
    vector_store.upsert_run_chunks(
        doc_id=doc_id,
        run_id=run_id,
        chunks=[
            {
                "doc_id": doc_id, "doc_title": "Doc", "chunk_index": 0,
                "page_from": 1, "page_to": 1, "section": "", "text": "only one",
                "char_start": 0, "char_end": 8,
            }
        ],
        dense_vectors=fake_dense(["only one"]),
        sparse_vectors=fake_sparse(["only one"]),
        source_sha256="a" * 64,
        index_fingerprint="f" * 64,
    )

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["requeued"] == [doc_id]
    assert vector_store.count_run_points(doc_id=doc_id, run_id=run_id) == 0
    assert len(submit.calls) == 1


def test_queued_unsubmitted_run_is_resubmitted_with_same_ids(job_store, vector_store, tmp_path):
    doc_id, run_id, task_id, pdf_path = _make_doc(job_store, tmp_path)
    # Run stays queued, submitted_at empty: API crashed before broker submit.

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["resubmitted"] == [doc_id]
    assert submit.calls[0]["task_id"] == task_id
    assert submit.calls[0]["run_id"] == run_id
    assert job_store.get_run(run_id)["submitted_at"]


def test_fresh_queued_submitted_run_is_left_for_the_broker(job_store, vector_store, tmp_path):
    doc_id, run_id, _, _ = _make_doc(job_store, tmp_path)
    job_store.mark_submitted(run_id)  # submitted just now — broker will deliver

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert submit.calls == []
    assert report["skipped"] == [doc_id]


def test_stale_queued_submitted_run_is_requeued_and_late_delivery_is_inert(
    job_store, vector_store, tmp_path
):
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path)
    stale_at = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()
    job_store.update_run(run_id, submitted_at=stale_at)

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["requeued"] == [doc_id]
    old_run = job_store.get_run(run_id)
    assert old_run["status"] == "failed"
    assert old_run["error_code"] == ERR_RUN_SUPERSEDED

    doc = job_store.get_document(doc_id)
    new_run_id = doc["current_run_id"]
    assert new_run_id != run_id
    assert doc["status"] == "pending"
    new_run = job_store.get_run(new_run_id)
    assert new_run["attempt"] == "2"
    assert submit.calls == [
        {
            "task_id": new_run["task_id"],
            "doc_id": doc_id,
            "run_id": new_run_id,
            "file_path": pdf_path,
        }
    ]

    # The broker eventually redelivers the lost message: superseded → no-op.
    result = _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path)
    assert result["status"] == "superseded"

    # ...while the requeued run completes the document.
    result = _execute_run(job_store, vector_store, tmp_path, doc_id, new_run_id, pdf_path)
    assert result["status"] == "completed"
    assert job_store.get_document(doc_id)["accepted_run_id"] == new_run_id


def test_stale_queued_run_respects_the_attempt_bound(job_store, vector_store, tmp_path):
    doc_id, run_id, _, _ = _make_doc(job_store, tmp_path)
    stale_at = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()
    job_store.update_run(
        run_id, submitted_at=stale_at, attempt=str(MAX_INDEX_ATTEMPTS)
    )

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["failed"] == [doc_id]
    assert submit.calls == []
    doc = job_store.get_document(doc_id)
    assert doc["status"] == "failed"
    assert doc["error_code"] == ERR_RUN_ATTEMPTS_EXHAUSTED


def test_duplicate_delivery_of_published_run_is_a_noop(job_store, vector_store, tmp_path):
    doc_id, run_id = _publish_doc(job_store, vector_store, tmp_path)
    count_before = vector_store.count_run_points(doc_id=doc_id, run_id=run_id)

    calls = {"dense": 0}

    def counting_dense(texts):
        calls["dense"] += 1
        return fake_dense(texts)

    doc = job_store.get_document(doc_id)
    result = run_indexing(
        doc_id=doc_id,
        run_id=run_id,
        file_path=doc["file_path"],
        title="Neighbor",
        job_store=job_store,
        vector_store=vector_store,
        embed_dense=counting_dense,
        embed_sparse=fake_sparse,
        canonical_text_path=str(tmp_path / f"{doc_id}.canonical.txt"),
    )

    assert result["status"] == "already_published"
    assert calls["dense"] == 0, "redelivery must not re-embed"
    assert vector_store.count_run_points(doc_id=doc_id, run_id=run_id) == count_before


def test_superseded_task_delivery_is_a_noop(job_store, vector_store, tmp_path):
    doc_id, run_id, _, pdf_path = _make_doc(job_store, tmp_path)
    job_store.update_run(run_id, status=RUN_RUNNING)
    submit = SubmitRecorder()
    recover_interrupted_runs(job_store=job_store, vector_store=vector_store, submit=submit)
    assert len(submit.calls) == 1

    # The broker redelivers the OLD task (acks-late): it must be inert.
    result = _execute_run(job_store, vector_store, tmp_path, doc_id, run_id, pdf_path)
    assert result["status"] == "superseded"
    assert vector_store.count_run_points(doc_id=doc_id, run_id=run_id) == 0


def test_attempt_bound_marks_stable_terminal_failure(job_store, vector_store, tmp_path):
    doc_id, run_id, _, _ = _make_doc(job_store, tmp_path)
    job_store.update_run(
        run_id, status=RUN_RUNNING, attempt=str(MAX_INDEX_ATTEMPTS)
    )

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )

    assert report["failed"] == [doc_id]
    assert submit.calls == []
    doc = job_store.get_document(doc_id)
    assert doc["status"] == "failed"
    assert doc["error_code"] == ERR_RUN_ATTEMPTS_EXHAUSTED


def test_legacy_and_incompatible_documents_are_rejected_not_queried(
    job_store, vector_store, tmp_path
):
    # Legacy shape: pre-run record without current_run_id/accepted_run_id.
    legacy_id = str(uuid.uuid4())
    job_store.client.hset(
        f"doc:{legacy_id}:meta",
        mapping={"title": "Old", "status": "completed", "num_chunks": "12"},
    )
    job_store.client.sadd("documents:set", legacy_id)

    submit = SubmitRecorder()
    report = recover_interrupted_runs(
        job_store=job_store, vector_store=vector_store, submit=submit
    )
    assert legacy_id in report["skipped"]
    assert submit.calls == []

    with pytest.raises(ReindexRequiredError):
        job_store.resolve_queryable_run(legacy_id, current_fingerprint="f" * 64)

    # Stale fingerprint on an otherwise healthy document.
    doc_id, _ = _publish_doc(job_store, vector_store, tmp_path)
    with pytest.raises(IndexConfigChangedError):
        job_store.resolve_queryable_run(doc_id, current_fingerprint="0" * 64)
    # Matching fingerprint resolves to the accepted run.
    doc = job_store.get_document(doc_id)
    assert (
        job_store.resolve_queryable_run(doc_id, current_fingerprint="f" * 64)
        == doc["accepted_run_id"]
    )

    # In-flight document is not-ready; unknown document is 404.
    pending_id, _, _, _ = _make_doc(job_store, tmp_path)
    with pytest.raises(DocumentNotReadyError):
        job_store.resolve_queryable_run(pending_id, current_fingerprint="f" * 64)
    with pytest.raises(DocumentNotFoundError):
        job_store.resolve_queryable_run("nope", current_fingerprint="f" * 64)


# ---------------------------------------------------------------------------
# Startup collection initialization: retrying, truthful on exhaustion
# ---------------------------------------------------------------------------


def _run_lifespan_startup():
    from app import main

    async def _startup():
        async with main.lifespan(main.app):
            pass

    asyncio.run(_startup())


def _stub_model_preload(monkeypatch, tmp_path):
    """Keep the lifespan's model warm-up trivial; models are not under test."""
    from app import main

    monkeypatch.setattr(main.settings, "upload_dir", str(tmp_path / "uploads"))
    for service in (main.embedding_service, main.sparse_encoder, main.reranker):
        monkeypatch.setattr(type(service), "model", property(lambda self: object()))


def test_startup_collection_init_exhaustion_fails_truthfully(
    monkeypatch, caplog, tmp_path
):
    from app import main
    from app.api.errors import ServiceUnavailableError

    def exhausted():
        raise ServiceUnavailableError()

    monkeypatch.setattr(main.vector_store, "ensure_collection", exhausted)
    _stub_model_preload(monkeypatch, tmp_path)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ServiceUnavailableError):
            _run_lifespan_startup()

    assert "will retry" not in caplog.text, (
        "startup must not promise a retry that never happens"
    )


def test_startup_collection_init_success_proceeds(monkeypatch, caplog, tmp_path):
    from app import main

    calls = {"n": 0}

    def ok():
        calls["n"] += 1

    monkeypatch.setattr(main.vector_store, "ensure_collection", ok)
    _stub_model_preload(monkeypatch, tmp_path)

    with caplog.at_level(logging.INFO):
        _run_lifespan_startup()

    assert calls["n"] == 1
    assert "Qdrant collection ready" in caplog.text


# ---------------------------------------------------------------------------
# The original public task URL stays correct through recovery
# ---------------------------------------------------------------------------


@pytest.fixture()
def api(job_store, vector_store, tmp_path, monkeypatch):
    """Documents router against the real stores with recorded dispatch."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import app.api.documents as documents_module
    from app.api.errors import register_error_handlers

    monkeypatch.setattr(settings, "upload_dir", str(tmp_path))

    submitted = []

    def fake_submit(*, task_id, doc_id, run_id, file_path, title):
        submitted.append(
            {"task_id": task_id, "doc_id": doc_id, "run_id": run_id, "file_path": file_path}
        )

    monkeypatch.setattr(documents_module, "submit_index_task", fake_submit)

    app = FastAPI()
    register_error_handlers(app)
    app.include_router(documents_module.router)
    app.dependency_overrides[documents_module.get_job_store] = lambda: job_store

    return TestClient(app), submitted, tmp_path


def test_original_task_url_reports_replacement_run_through_recovery(
    api, job_store, vector_store, tmp_path
):
    client, submitted, _ = api
    source_dir = tmp_path / "fixtures"
    source_dir.mkdir(exist_ok=True)
    content = Path(make_pdf(source_dir / "a.pdf", [PAGE_ONE, PAGE_TWO])).read_bytes()

    # 1. Upload and capture the public status URL.
    upload = client.post(
        "/documents",
        files={"file": ("a.pdf", content, "application/pdf")},
        headers={"Idempotency-Key": "key-recovery"},
    )
    assert upload.status_code == 202
    body = upload.json()
    task_id, doc_id, status_url = body["task_id"], body["doc_id"], body["status_url"]
    assert status_url == f"/documents/tasks/{task_id}"
    assert len(submitted) == 1

    # 2. The broker loses the message: the submission goes stale and startup
    #    recovery requeues the document as a replacement run.
    stale_at = (datetime.now(timezone.utc) - timedelta(seconds=3600)).isoformat()
    old_run_id = job_store.get_document(doc_id)["current_run_id"]
    job_store.update_run(old_run_id, submitted_at=stale_at)
    report = recover_interrupted_runs(
        job_store=job_store,
        vector_store=vector_store,
        submit=lambda **kwargs: submitted.append(kwargs),
    )
    assert report["requeued"] == [doc_id]
    doc = job_store.get_document(doc_id)
    new_run_id = doc["current_run_id"]
    assert new_run_id != old_run_id

    # 3. The replacement run completes while the ORIGINAL Celery task result
    #    stays pending/absent (the fake broker never executed it).
    result = _execute_run(
        job_store, vector_store, tmp_path, doc_id, new_run_id, submitted[-1]["file_path"]
    )
    assert result["status"] == "completed"

    # 4. Polling the ORIGINAL URL must report the completed state and the
    #    accepted replacement run — never the stale Celery pending state.
    status = client.get(status_url)
    assert status.status_code == 200
    payload = status.json()
    assert payload["status"] == "completed"
    assert payload["result"]["run_id"] == new_run_id

    # 5. A late failure of the superseded attempt must not clobber the
    #    accepted replacement.
    job_store.fail_run(
        run_id=old_run_id, doc_id=doc_id, code="INTERNAL_ERROR", message="late"
    )
    status = client.get(status_url)
    assert status.json()["status"] == "completed"
    assert status.json()["result"]["run_id"] == new_run_id

    # 6. Replaying the original idempotency key returns the same public URL.
    replay = client.post(
        "/documents",
        files={"file": ("a.pdf", content, "application/pdf")},
        headers={"Idempotency-Key": "key-recovery"},
    )
    assert replay.status_code == 202
    assert replay.json()["status_url"] == status_url
    assert replay.json()["task_id"] == task_id
