"""Upload idempotency wire contract against real Redis.

Catches: double indexing on retries, conflicting key reuse going undetected,
orphaned upload files on dedup, raw broker errors leaking into responses, and
races where two concurrent uploads both win the reservation.
"""

import threading
from pathlib import Path

import pytest

from tests.helpers.pdfgen import make_pdf

pytestmark = pytest.mark.integration


@pytest.fixture()
def api(job_store, tmp_path, monkeypatch):
    """Minimal app with the documents router, DI'd store, recorded dispatch."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import app.api.documents as documents_module
    from app.api.errors import register_error_handlers
    from app.config import settings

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


def _pdf(tmp_path, name: str, text: str) -> bytes:
    # Fixture sources live in a subdirectory so *.pdf glob assertions on the
    # upload dir (tmp_path itself) only ever count uploaded files.
    source_dir = tmp_path / "fixtures"
    source_dir.mkdir(exist_ok=True)
    return Path(make_pdf(source_dir / name, [text])).read_bytes()


def _upload(client, content: bytes, *, key: str | None = None, title: str | None = None,
            filename: str = "doc.pdf"):
    data = {}
    if title is not None:
        data["title"] = title
    headers = {}
    if key is not None:
        headers["Idempotency-Key"] = key
    return client.post(
        "/documents",
        files={"file": (filename, content, "application/pdf")},
        data=data,
        headers=headers,
    )


def test_same_key_same_request_replays_identical_ids(api):
    client, submitted, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha contract text")

    first = _upload(client, content, key="key-1", title="Contract")
    second = _upload(client, content, key="key-1", title="Contract")

    assert first.status_code == 202 and second.status_code == 202
    body1, body2 = first.json(), second.json()
    assert body1["doc_id"] == body2["doc_id"]
    assert body1["task_id"] == body2["task_id"]
    assert body1["status_url"] == body2["status_url"]
    assert body1["document_url"] == body2["document_url"]
    assert first.headers["Location"] == body1["status_url"]
    assert second.headers["Location"] == body2["status_url"]
    assert len(submitted) == 1, "replay must not dispatch a second indexing task"
    # The replayed duplicate upload file must not linger next to the original.
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_same_key_different_content_returns_409(api):
    client, submitted, tmp_path = api
    first = _upload(client, _pdf(tmp_path, "a.pdf", "Alpha"), key="key-2")
    conflict = _upload(client, _pdf(tmp_path, "b.pdf", "Different bytes entirely"), key="key-2")

    assert first.status_code == 202
    assert conflict.status_code == 409
    body = conflict.json()
    assert body["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert body["error"]["retryable"] is False
    assert len(submitted) == 1
    # The rejected duplicate upload must not leak a file into the upload dir.
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_same_key_different_title_returns_409(api):
    client, _, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    _upload(client, content, key="key-3", title="Title A")
    conflict = _upload(client, content, key="key-3", title="Title B")
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_no_key_identical_content_deduplicates(api):
    client, submitted, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    first = _upload(client, content, title="Same")
    second = _upload(client, content, title="Same")

    assert first.json()["doc_id"] == second.json()["doc_id"]
    assert len(submitted) == 1
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_keyed_upload_also_deduplicates_later_keyless_uploads(api):
    """A keyed upload publishes the content-hash reservation, so a key-less
    retry of the same bytes/title replays it instead of re-indexing."""
    client, submitted, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    keyed = _upload(client, content, key="key-x", title="Same")
    assert keyed.status_code == 202

    keyless = _upload(client, content, title="Same")

    assert keyless.status_code == 202
    assert keyless.json()["doc_id"] == keyed.json()["doc_id"]
    assert keyless.json()["task_id"] == keyed.json()["task_id"]
    assert len(submitted) == 1, "key-less replay must not dispatch a second task"
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_different_key_same_content_still_creates_a_new_document(api):
    """Different Idempotency-Keys are distinct logical uploads: content-hash
    dedup only applies to key-less uploads, never across client keys."""
    client, submitted, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    first = _upload(client, content, key="key-y1", title="Same")
    second = _upload(client, content, key="key-y2", title="Same")

    assert first.status_code == 202 and second.status_code == 202
    assert first.json()["doc_id"] != second.json()["doc_id"]
    assert len(submitted) == 2


def test_concurrent_same_key_reservations_have_one_winner(job_store):
    results = []
    errors = []

    def attempt():
        try:
            results.append(
                job_store.reserve(
                    reserve_key="client:race",
                    request_fingerprint="f" * 64,
                    doc_id="doc-race",
                    task_id="task-race",
                    run_id="run-race",
                    title="Race",
                )
            )
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    winners = [r for r in results if r.won]
    assert len(winners) == 1, f"expected exactly one reservation winner, got {len(winners)}"
    assert all(r.doc_id == "doc-race" and r.task_id == "task-race" for r in results)


def test_idempotency_key_over_128_chars_rejected(api):
    client, _, tmp_path = api
    response = _upload(client, _pdf(tmp_path, "a.pdf", "Alpha"), key="k" * 129)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_submission_failure_is_recorded_safely_and_replayed(api, monkeypatch):
    client, submitted, tmp_path = api

    def failing_submit(**kwargs):
        raise ConnectionError("broker secret-host down")

    import app.api.documents as documents_module

    monkeypatch.setattr(documents_module, "submit_index_task", failing_submit)

    content = _pdf(tmp_path, "a.pdf", "Alpha")
    response = _upload(client, content, key="key-4")
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "failed"
    assert "broker secret-host down" not in response.text

    doc = client.get(f"/documents/{body['doc_id']}")
    assert doc.status_code == 200
    assert doc.json()["status"] == "failed"
    assert "broker secret-host down" not in doc.text

    replay = _upload(client, content, key="key-4")
    assert replay.status_code == 202
    assert replay.json()["doc_id"] == body["doc_id"]
    assert replay.json()["task_id"] == body["task_id"]
    assert replay.json()["status"] == "failed"
    assert len(submitted) == 0


def test_auto_key_failed_submission_can_be_retried_with_fresh_ids(api, monkeypatch):
    client, submitted, tmp_path = api
    import app.api.documents as documents_module

    def failing_submit(**kwargs):
        raise ConnectionError("broker down")

    monkeypatch.setattr(documents_module, "submit_index_task", failing_submit)
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    failed = _upload(client, content)
    assert failed.json()["status"] == "failed"

    def working_submit(*, task_id, doc_id, run_id, file_path, title):
        submitted.append({"task_id": task_id, "doc_id": doc_id, "run_id": run_id})

    monkeypatch.setattr(documents_module, "submit_index_task", working_submit)
    retried = _upload(client, content)

    assert retried.status_code == 202
    assert retried.json()["status"] == "pending"
    assert retried.json()["doc_id"] != failed.json()["doc_id"]
    assert len(submitted) == 1


def test_get_document_returns_info_and_404_envelope(api):
    client, _, tmp_path = api
    response = _upload(client, _pdf(tmp_path, "a.pdf", "Alpha"), title="Contract")
    doc_id = response.json()["doc_id"]

    doc = client.get(f"/documents/{doc_id}")
    assert doc.status_code == 200
    assert doc.json()["doc_id"] == doc_id
    assert doc.json()["title"] == "Contract"

    missing = client.get("/documents/does-not-exist")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


def test_title_resolution_end_to_end(api):
    client, _, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    response = _upload(client, content, title="   ", filename="annual report.pdf")
    assert response.json()["title"] == "annual report"


def test_task_status_derives_from_records_not_stale_celery_result(api, job_store):
    """The public task URL tracks the document's current run: after a
    recovery-style replacement (same logical task, new run) the original URL
    reports the replacement's state even though the original Celery result
    is permanently pending."""
    client, _, tmp_path = api
    content = _pdf(tmp_path, "a.pdf", "Alpha")
    upload = _upload(client, content, key="key-status")
    task_id = upload.json()["task_id"]
    doc_id = upload.json()["doc_id"]

    # Recovery-shaped replacement: new current run under the SAME public task.
    new_run_id = "run-replacement"
    job_store.create_run(run_id=new_run_id, doc_id=doc_id, attempt=2, task_id=task_id)
    job_store.update_document(doc_id, current_run_id=new_run_id, status="processing")
    job_store.update_run(new_run_id, status="persisted", expected_chunk_count="3")
    assert job_store.publish_run(doc_id=doc_id, run_id=new_run_id)

    status = client.get(f"/documents/tasks/{task_id}")
    assert status.status_code == 200
    payload = status.json()
    assert payload["status"] == "completed"
    assert payload["result"]["run_id"] == new_run_id
    assert payload["result"]["doc_id"] == doc_id

    # Task listing uses the same stable logical task identity.
    tasks = client.get("/documents/tasks", params={"status": "completed"})
    assert [t["task_id"] for t in tasks.json()["tasks"]] == [task_id]


# ---------------------------------------------------------------------------
# Atomic upload initialization (no partial reservation/document windows)
# ---------------------------------------------------------------------------


def test_failed_initialization_leaves_no_partial_state_and_retry_succeeds(
    api, job_store
):
    import redis.exceptions

    client, submitted, tmp_path = api
    # Corrupt a collection key so initialization fails its pre-flight checks.
    job_store.client.set("documents:set", "corrupted")
    content = _pdf(tmp_path, "a.pdf", "Alpha")

    # The upload fails as a technical error — never a 202 with phantom IDs.
    with pytest.raises(redis.exceptions.ResponseError, match="WRONGTYPE"):
        _upload(client, content, key="key-atomic")

    # Nothing partial: no reservation, no document, no run, no task index.
    assert job_store.client.keys("idem:*") == []
    assert job_store.client.keys("doc:*") == []
    assert job_store.client.keys("run:*") == []
    assert job_store.client.keys("task:*") == []

    # The identical retry initializes fully and every returned URL resolves.
    job_store.client.delete("documents:set")
    retry = _upload(client, content, key="key-atomic")
    assert retry.status_code == 202
    body = retry.json()
    assert client.get(body["status_url"]).status_code == 200
    assert client.get(body["document_url"]).status_code == 200
    # The duplicate file from the failed attempt was cleaned on replay.
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_concurrent_initialization_has_one_winner(job_store):
    import threading

    results = []
    errors = []

    def attempt():
        try:
            results.append(
                job_store.initialize_upload(
                    reserve_key="client:race-init",
                    request_fingerprint="f" * 64,
                    doc_id="doc-race",
                    task_id="task-race",
                    run_id="run-race",
                    title="Race",
                    file_path="/tmp/race.pdf",
                    file_size=1,
                    source_sha256="a" * 64,
                    index_fingerprint="f" * 64,
                    normalized_pdf_path="/tmp/race.norm.pdf",
                    canonical_text_path="/tmp/race.canonical.txt",
                )
            )
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    winners = [r for r in results if r.won]
    assert len(winners) == 1, f"expected exactly one initialization winner, got {len(winners)}"
    assert all(r.doc_id == "doc-race" and r.task_id == "task-race" for r in results)
    # The records exist exactly once and are consistent.
    assert job_store.get_document("doc-race")["current_run_id"] == "run-race"
    assert job_store.get_run("run-race")["task_id"] == "task-race"
    assert job_store.get_doc_id_for_task("task-race") == "doc-race"


def test_initialize_upload_conflict_detection_matches_reserve(job_store):
    from app.api.errors import IdempotencyConflictError

    first = job_store.initialize_upload(
        reserve_key="client:conflict-init",
        request_fingerprint="f" * 64,
        doc_id="doc-1",
        task_id="task-1",
        run_id="run-1",
        title="One",
        file_path="/tmp/1.pdf",
        file_size=1,
        source_sha256="a" * 64,
        index_fingerprint="f" * 64,
        normalized_pdf_path="/tmp/1.norm.pdf",
        canonical_text_path="/tmp/1.canonical.txt",
    )
    assert first.won is True

    replay = job_store.initialize_upload(
        reserve_key="client:conflict-init",
        request_fingerprint="f" * 64,
        doc_id="doc-2",
        task_id="task-2",
        run_id="run-2",
        title="One",
        file_path="/tmp/2.pdf",
        file_size=1,
        source_sha256="a" * 64,
        index_fingerprint="f" * 64,
        normalized_pdf_path="/tmp/2.norm.pdf",
        canonical_text_path="/tmp/2.canonical.txt",
    )
    assert replay.won is False
    assert replay.doc_id == "doc-1"  # the original IDs, never the new ones
    assert job_store.get_document("doc-2") is None

    with pytest.raises(IdempotencyConflictError):
        job_store.initialize_upload(
            reserve_key="client:conflict-init",
            request_fingerprint="0" * 64,  # different content
            doc_id="doc-3",
            task_id="task-3",
            run_id="run-3",
            title="One",
            file_path="/tmp/3.pdf",
            file_size=1,
            source_sha256="b" * 64,
            index_fingerprint="f" * 64,
            normalized_pdf_path="/tmp/3.norm.pdf",
            canonical_text_path="/tmp/3.canonical.txt",
        )
