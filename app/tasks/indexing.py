"""Celery tasks for document indexing, run publication, and startup recovery.

The worker path is the canonical one: streamed upload on disk → canonical
page-addressable text → offset-exact chunks → dense+sparse embeddings →
run-scoped Qdrant points → exact count verification → publication of
``accepted_run_id``. A document is queryable only through its accepted,
published run.

Recovery runs on Celery worker startup (single-worker assumption): verified
persisted runs are published without re-indexing; incomplete runs are cleaned
and requeued within the attempt bound; broker-unsubmitted queued runs are
resubmitted with their original IDs; queued runs whose broker submission went
stale (older than ``RECOVERY_STALE_QUEUE_SECONDS`` — the message is presumed
lost to a broker flush/rollback) are superseded and requeued as a new attempt.
Duplicate delivery of a published run and delivery of a superseded run are
both no-ops.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from app.api.errors import AppError
from app.config import settings
from app.services.chunker import chunk_canonical_text
from app.services.ingestion import extract_canonical, normalized_pdf_path_for
from app.services.job_store import (
    DOC_COMPLETED,
    DOC_PENDING,
    DOC_PROCESSING,
    ERR_INDEX_COUNT_MISMATCH,
    ERR_INTERNAL,
    ERR_RUN_ATTEMPTS_EXHAUSTED,
    ERR_RUN_SUPERSEDED,
    MAX_INDEX_ATTEMPTS,
    RUN_FAILED,
    RUN_PERSISTED,
    RUN_PUBLISHED,
    RUN_QUEUED,
    RUN_RUNNING,
    JobStore,
    new_id,
)
from app.services.vector_store import VectorStore
from app.tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


class IndexCountMismatchError(Exception):
    """Persisted point count differs from the expected chunk count."""


def run_indexing(
    *,
    doc_id: str,
    run_id: str,
    file_path: str,
    title: str,
    job_store: JobStore,
    vector_store: VectorStore,
    embed_dense,
    embed_sparse,
    canonical_text_path: str,
    max_pages: int | None = None,
) -> dict:
    """Execute one indexing run end to end (synchronous, broker-free).

    Idempotent under duplicate delivery: an already-published run returns
    early, and a run that is no longer the document's current run is inert.
    """
    run = job_store.get_run(run_id)
    doc = job_store.get_document(doc_id)
    if run is None or doc is None:
        raise IndexCountMismatchError(f"Unknown run {run_id} or document {doc_id}")

    if run.get("status") == RUN_PUBLISHED:
        logger.info(f"[{doc_id}] run {run_id} already published; duplicate delivery is a no-op")
        return {"doc_id": doc_id, "run_id": run_id, "status": "already_published",
                "num_chunks": int(run.get("expected_chunk_count") or 0)}
    if doc.get("current_run_id") != run_id:
        logger.info(f"[{doc_id}] run {run_id} superseded by {doc.get('current_run_id')}; no-op")
        return {"doc_id": doc_id, "run_id": run_id, "status": "superseded"}

    try:
        job_store.update_run(run_id, status=RUN_RUNNING)
        job_store.update_document(doc_id, status=DOC_PROCESSING)

        # Clear any partial points from a previously crashed attempt of this
        # same run (deterministic IDs make the rewrite exact).
        vector_store.delete_run(doc_id=doc_id, run_id=run_id)

        # 1. Canonical extraction (page-addressable, NFC/LF normalized; a DOCX
        # source is first converted to its normalized PDF server-side path)
        logger.info(f"[{doc_id}] Step 1: canonical extraction")
        canonical = extract_canonical(
            file_path,
            max_pages=max_pages if max_pages is not None else settings.max_document_pages,
            normalized_pdf_path=normalized_pdf_path_for(
                file_path, upload_dir=settings.upload_dir, doc_id=doc_id
            ),
            canonical_text_path=canonical_text_path,
        )

        # 2. Offset-exact chunking
        logger.info(f"[{doc_id}] Step 2: chunking")
        chunks = chunk_canonical_text(
            canonical.text, canonical.pages, doc_id=doc_id, doc_title=title
        )
        expected = len(chunks)
        job_store.update_run(run_id, expected_chunk_count=str(expected))

        # 3. Embeddings (dense + sparse)
        logger.info(f"[{doc_id}] Step 3: embeddings for {expected} chunks")
        texts = [c["text"] for c in chunks]
        dense_vectors = embed_dense(texts)
        sparse_vectors = embed_sparse(texts)

        # 4. Run-scoped upsert
        logger.info(f"[{doc_id}] Step 4: upsert run {run_id}")
        vector_store.upsert_run_chunks(
            doc_id=doc_id,
            run_id=run_id,
            chunks=chunks,
            dense_vectors=dense_vectors,
            sparse_vectors=sparse_vectors,
            source_sha256=doc["source_sha256"],
            index_fingerprint=doc["index_fingerprint"],
        )

        # 5. Exact count verification — the publication precondition
        actual = vector_store.count_run_points(doc_id=doc_id, run_id=run_id)
        if actual != expected:
            vector_store.delete_run(doc_id=doc_id, run_id=run_id)
            raise IndexCountMismatchError(
                f"Expected {expected} chunks but found {actual} points"
            )
        job_store.update_run(run_id, status=RUN_PERSISTED)

        # 6. Publication: only now does the document become queryable
        if not job_store.publish_run(doc_id=doc_id, run_id=run_id):
            logger.warning(f"[{doc_id}] run {run_id} lost currency before publish; no-op")
            return {"doc_id": doc_id, "run_id": run_id, "status": "superseded"}

        logger.info(f"[{doc_id}] Indexing completed: {expected} chunks (run {run_id})")
        return {"doc_id": doc_id, "run_id": run_id, "num_chunks": expected, "status": "completed"}

    except AppError as exc:
        job_store.fail_run(run_id=run_id, doc_id=doc_id, code=exc.code, message=exc.message)
        raise
    except IndexCountMismatchError as exc:
        job_store.fail_run(
            run_id=run_id, doc_id=doc_id, code=ERR_INDEX_COUNT_MISMATCH, message=str(exc)
        )
        raise
    except Exception:
        logger.exception(f"[{doc_id}] Indexing failed")
        job_store.fail_run(
            run_id=run_id, doc_id=doc_id, code=ERR_INTERNAL, message="Indexing failed"
        )
        raise


@celery_app.task(bind=True, name="app.tasks.indexing.index_document")
def index_document(self, doc_id: str, run_id: str, file_path: str, title: str) -> dict:
    """Celery entry point: inject production stores and encoders."""
    from app.services.job_store import get_job_store
    from app.services.search import embedding_service
    from app.services.sparse_encoder import sparse_encoder
    from app.services.vector_store import vector_store

    return run_indexing(
        doc_id=doc_id,
        run_id=run_id,
        file_path=file_path,
        title=title,
        job_store=get_job_store(),
        vector_store=vector_store,
        embed_dense=embedding_service.embed_texts,
        embed_sparse=sparse_encoder.embed_documents,
        canonical_text_path=str(Path(settings.upload_dir) / f"{doc_id}.canonical.txt"),
    )


def _queue_submission_is_live(submitted_at: str) -> bool:
    """A recent broker submission is trusted to be delivered by the broker.

    Returns False (heal instead of stranding the document) when the submission
    is older than ``RECOVERY_STALE_QUEUE_SECONDS`` or its timestamp is
    unreadable: a queue message that old would have been consumed by any live
    worker already, so its absence means it is gone for good.
    """
    try:
        submitted = datetime.fromisoformat(submitted_at)
    except ValueError:
        return False
    age = (datetime.now(timezone.utc) - submitted).total_seconds()
    return age <= settings.recovery_stale_queue_seconds


def recover_interrupted_runs(*, job_store: JobStore, vector_store: VectorStore, submit) -> dict:
    """Single-worker startup recovery over all known documents.

    - published run: no-op (repair the doc pointer if a crash split the pair);
    - persisted run with a verified count: publish without re-indexing;
    - running run (crashed) or persisted with a count mismatch: clean the
      partial points, then requeue as a new attempt within the bound —
      the broker's own redelivery of the old task is neutralized by the
      superseded guard in run_indexing;
    - queued run never submitted to the broker: resubmit with the same IDs;
    - queued run whose submission went stale: presumed broker loss — supersede
      and requeue as a new attempt (a late redelivery is inert);
    - freshly queued+submitted / failed / legacy documents: left alone.
    """
    report: dict[str, list[str]] = {
        "published": [],
        "requeued": [],
        "resubmitted": [],
        "failed": [],
        "skipped": [],
    }
    for doc_id in job_store.list_documents():
        doc = job_store.get_document(doc_id)
        if not doc:
            continue
        run_id = doc.get("current_run_id") or ""
        if not run_id:
            report["skipped"].append(doc_id)  # legacy pre-run document
            continue
        run = job_store.get_run(run_id)
        if not run:
            report["skipped"].append(doc_id)
            continue

        status = run.get("status")
        if status == RUN_PUBLISHED:
            if doc.get("accepted_run_id") != run_id:
                job_store.update_document(
                    doc_id, accepted_run_id=run_id, status=DOC_COMPLETED
                )
            continue

        if status == RUN_PERSISTED:
            expected = int(run.get("expected_chunk_count") or 0)
            actual = vector_store.count_run_points(doc_id=doc_id, run_id=run_id)
            if expected > 0 and actual == expected:
                if job_store.publish_run(doc_id=doc_id, run_id=run_id):
                    report["published"].append(doc_id)
                continue
            # count mismatch → fall through to clean + requeue
        elif status == RUN_QUEUED:
            submitted_at = run.get("submitted_at") or ""
            if not submitted_at:
                submit(
                    task_id=run["task_id"],
                    doc_id=doc_id,
                    run_id=run_id,
                    file_path=doc["file_path"],
                    title=doc.get("title", ""),
                )
                job_store.mark_submitted(run_id)
                report["resubmitted"].append(doc_id)
                continue
            if _queue_submission_is_live(submitted_at):
                report["skipped"].append(doc_id)  # live message in the broker
                continue
            # Stale submission: the broker lost the message — fall through to
            # clean + requeue as a new attempt; a late redelivery of the old
            # task is neutralized by the superseded guard.
        elif status == RUN_FAILED:
            report["skipped"].append(doc_id)
            continue
        # RUN_RUNNING (crashed), persisted-with-mismatch, or stale-queued:
        # clean + requeue.

        vector_store.delete_run(doc_id=doc_id, run_id=run_id)
        attempt = int(run.get("attempt") or 1)
        if attempt >= MAX_INDEX_ATTEMPTS:
            job_store.fail_run(
                run_id=run_id,
                doc_id=doc_id,
                code=ERR_RUN_ATTEMPTS_EXHAUSTED,
                message="Indexing attempts exhausted",
            )
            report["failed"].append(doc_id)
            continue

        # The public task_id identifies the LOGICAL indexing operation and
        # must survive recovery: the replacement run reuses it, so the
        # original status URL keeps working (run_id identifies the attempt).
        new_run_id = new_id()
        new_task_id = doc.get("task_id") or new_id()
        job_store.create_run(run_id=new_run_id, doc_id=doc_id, attempt=attempt + 1, task_id=new_task_id)
        job_store.update_document(
            doc_id,
            current_run_id=new_run_id,
            status=DOC_PENDING,
            error_code="",
            error_message="",
        )
        job_store.fail_run(
            run_id=run_id,
            doc_id=doc_id,
            code=ERR_RUN_SUPERSEDED,
            message="Run superseded by recovery requeue",
        )
        submit(
            task_id=new_task_id,
            doc_id=doc_id,
            run_id=new_run_id,
            file_path=doc["file_path"],
            title=doc.get("title", ""),
        )
        job_store.mark_submitted(new_run_id)
        report["requeued"].append(doc_id)

    return report


def recover_with_production_stores() -> dict:
    """Wire recovery to the process singletons (Celery worker_ready hook)."""
    from app.services.job_store import get_job_store
    from app.services.vector_store import vector_store
    from app.tasks.celery_app import submit_index_task

    return recover_interrupted_runs(
        job_store=get_job_store(), vector_store=vector_store, submit=submit_index_task
    )
