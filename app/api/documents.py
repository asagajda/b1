"""API routes for document management: upload, list, task status."""

import logging
import uuid
from pathlib import Path
from typing import Optional

import redis.exceptions
from fastapi import APIRouter, Depends, File, Form, Header, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.config import settings
from app.models.schemas import (
    DocumentUploadResponse,
    DocumentInfo,
    DocumentListResponse,
    TaskInfo,
    TaskListResponse,
    TaskStatusResponse,
    TaskStatus,
)
from app.api.errors import DocumentNotFoundError, IdempotencyConflictError, TaskNotFoundError
from app.services.file_store import StoredUpload, save_upload
from app.services.fingerprint import (
    compute_request_fingerprint,
    get_current_index_fingerprint,
    hash_idempotency_key,
    resolve_title,
)
from app.services.ingestion import normalized_pdf_path_for
from app.services.job_store import (
    ERR_TASK_SUBMISSION_FAILED,
    JobStore,
    Reservation,
    get_job_store,
)
from app.tasks.celery_app import submit_index_task

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def _record_for(reservation: Reservation, status: str) -> dict:
    return {
        "doc_id": reservation.doc_id,
        "title": reservation.title,
        "task_id": reservation.task_id,
        "status": status,
        "status_url": f"/documents/tasks/{reservation.task_id}",
        "document_url": f"/documents/{reservation.doc_id}",
    }


def _register_and_dispatch(
    *,
    stored: StoredUpload,
    form_title: Optional[str],
    idempotency_key: Optional[str],
    job_store: JobStore,
) -> dict:
    """Resolve identity, atomically reserve, create records, dispatch.

    Synchronous (runs in the threadpool): Redis and broker calls must never
    block the event loop.
    """
    title = resolve_title(form_title=form_title, original_filename=stored.original_filename)
    index_fingerprint = get_current_index_fingerprint()
    request_fingerprint = compute_request_fingerprint(
        source_sha256=stored.sha256, title=title, index_fingerprint=index_fingerprint
    )
    if idempotency_key is not None:
        reserve_key = f"client:{hash_idempotency_key(idempotency_key)}"
    else:
        reserve_key = f"auto:{request_fingerprint}"

    def _initialize() -> Reservation:
        # Atomic: reservation + document/run/task records in one Lua script —
        # a failure can never leave IDs pointing at a missing document.
        doc_id, task_id, run_id = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
        return job_store.initialize_upload(
            reserve_key=reserve_key,
            request_fingerprint=request_fingerprint,
            doc_id=doc_id,
            task_id=task_id,
            run_id=run_id,
            title=title,
            file_path=stored.path,
            file_size=stored.size_bytes,
            source_sha256=stored.sha256,
            index_fingerprint=index_fingerprint,
            normalized_pdf_path=normalized_pdf_path_for(
                stored.path, upload_dir=settings.upload_dir, doc_id=doc_id
            ),
            canonical_text_path=str(
                Path(settings.upload_dir) / f"{doc_id}.canonical.txt"
            ),
        )

    try:
        reservation = _initialize()

        if not reservation.won and idempotency_key is None:
            # Header-less clients cannot rotate their key; a permanently failed
            # record must not block re-uploading the same content forever.
            existing = job_store.get_document(reservation.doc_id)
            if existing is not None and existing.get("status") == "failed":
                job_store.release_reservation(reserve_key)
                reservation = _initialize()
    except redis.exceptions.ResponseError:
        # The script's pre-flight rejected the write set, so by construction
        # nothing was registered: the just-saved upload is ours to drop.
        # (Ambiguous transport failures keep the file — a completed script
        # may already reference it.)
        Path(stored.path).unlink(missing_ok=True)
        raise

    if reservation.won and idempotency_key is not None:
        # Publish the content-hash reservation too, so a later key-less upload
        # of the same content/title/config deduplicates onto this document
        # instead of silently re-indexing a duplicate. A corrupted content
        # reservation must never fail the keyed upload itself.
        try:
            job_store.reserve(
                reserve_key=f"auto:{request_fingerprint}",
                request_fingerprint=request_fingerprint,
                doc_id=reservation.doc_id,
                task_id=reservation.task_id,
                run_id=reservation.run_id,
                title=reservation.title,
            )
        except Exception:
            logger.warning(
                f"Could not publish content reservation for doc_id={reservation.doc_id}"
            )

    if not reservation.won:
        # Replay: drop the just-saved duplicate file (ours, never the winner's)
        # and return the recorded IDs without a second indexing execution.
        Path(stored.path).unlink(missing_ok=True)
        doc = job_store.get_document(reservation.doc_id)
        status = (doc or {}).get("status", "pending")
        logger.info(f"Idempotent replay: doc_id={reservation.doc_id}")
        return _record_for(reservation, status)

    status = "pending"
    try:
        submit_index_task(
            task_id=reservation.task_id,
            doc_id=reservation.doc_id,
            run_id=reservation.run_id,
            file_path=stored.path,
            title=reservation.title,
        )
        job_store.mark_submitted(reservation.run_id)
    except Exception:
        # Safe failure: the record keeps a stable code, never raw broker errors.
        logger.exception(f"Broker submission failed for doc_id={reservation.doc_id}")
        job_store.fail_run(
            run_id=reservation.run_id,
            doc_id=reservation.doc_id,
            code=ERR_TASK_SUBMISSION_FAILED,
            message="Task submission failed",
        )
        status = "failed"

    return _record_for(reservation, status)


@router.post("", response_model=DocumentUploadResponse, status_code=202)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    idempotency_key: Optional[str] = Header(
        default=None, alias="Idempotency-Key", max_length=128
    ),
    job_store: JobStore = Depends(get_job_store),
):
    """
    Upload a PDF document and start background indexing.

    Optional `Idempotency-Key` header: retrying with the same key and the same
    content/title returns the original identifiers without re-indexing;
    reusing the key with different content returns 409 IDEMPOTENCY_CONFLICT.
    Without a key, identical content/title/index configuration deduplicates
    automatically.
    """
    stored = await save_upload(
        file, upload_dir=settings.upload_dir, max_bytes=settings.upload_max_bytes
    )
    try:
        record = await run_in_threadpool(
            _register_and_dispatch,
            stored=stored,
            form_title=title,
            idempotency_key=idempotency_key,
            job_store=job_store,
        )
    except IdempotencyConflictError:
        # Conflict means we will not register this upload: drop the duplicate
        # file instead of leaking it next to the winner's.
        Path(stored.path).unlink(missing_ok=True)
        raise
    response.headers["Location"] = record["status_url"]
    logger.info(
        f"Upload accepted: doc_id={record['doc_id']}, size={stored.size_bytes}, "
        f"status={record['status']}"
    )
    return DocumentUploadResponse(**record)


def _to_document_info(doc_id: str, meta: dict) -> DocumentInfo:
    try:
        status = TaskStatus(meta.get("status", "pending"))
    except ValueError:
        status = TaskStatus.PENDING
    return DocumentInfo(
        doc_id=doc_id,
        title=meta.get("title", "Unknown"),
        status=status,
        num_chunks=int(meta["num_chunks"]) if meta.get("num_chunks") else None,
        created_at=meta.get("created_at"),
        error=meta.get("error_message") or meta.get("error") or None,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(job_store: JobStore = Depends(get_job_store)):
    """List all uploaded documents with their status."""
    metas = job_store.get_documents(job_store.list_documents())
    documents = [_to_document_info(doc_id, meta) for doc_id, meta in metas.items()]
    documents.sort(key=lambda d: d.created_at or "", reverse=True)
    return DocumentListResponse(documents=documents)


@router.get("/tasks", response_model=TaskListResponse)
def list_tasks(
    status: Optional[TaskStatus] = Query(default=None, description="Filter by status; default: in-progress only"),
    job_store: JobStore = Depends(get_job_store),
):
    """
    List indexing tasks.

    By default returns only in-progress tasks (pending/processing).
    Pass ?status=completed|failed|pending|processing to filter explicitly.

    Status is read from the document records in Redis (written by the
    indexing task), so a task whose worker died mid-run may appear
    stuck in "processing" until startup recovery requeues it — use
    /documents/tasks/{task_id} for the authoritative state of one task.
    """
    in_progress = {TaskStatus.PENDING, TaskStatus.PROCESSING}
    metas = job_store.get_documents(job_store.list_documents())
    tasks = []

    for doc_id, meta in metas.items():
        task_id = meta.get("task_id")
        if not task_id:
            continue

        try:
            task_status = TaskStatus(meta.get("status", "pending"))
        except ValueError:
            continue

        if status is not None:
            if task_status != status:
                continue
        elif task_status not in in_progress:
            continue

        tasks.append(TaskInfo(
            task_id=task_id,
            doc_id=doc_id,
            title=meta.get("title", "Unknown"),
            status=task_status,
            created_at=meta.get("created_at"),
        ))

    tasks.sort(key=lambda t: t.created_at or "", reverse=True)
    return TaskListResponse(tasks=tasks)


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def get_task_status(task_id: str, job_store: JobStore = Depends(get_job_store)):
    """Get the status of an indexing task; unknown task IDs return 404.

    The task_id is the LOGICAL indexing operation: status is resolved from
    the document record and its current run (kept truthful by the worker and
    by startup recovery), never from Celery result metadata — an AsyncResult
    belonging to an obsolete run attempt may be pending, failed, or stale and
    must not leak into the public contract.
    """
    doc_id = job_store.get_doc_id_for_task(task_id)
    if doc_id is None:
        raise TaskNotFoundError(f"Task {task_id} not found")

    doc = job_store.get_document(doc_id) or {}
    try:
        status = TaskStatus(doc.get("status", "pending"))
    except ValueError:
        status = TaskStatus.PENDING

    response = TaskStatusResponse(task_id=task_id, status=status, doc_id=doc_id)

    if status == TaskStatus.COMPLETED:
        accepted = doc.get("accepted_run_id") or ""
        run = job_store.get_run(accepted) or {}
        response.result = {
            "doc_id": doc_id,
            "run_id": accepted,
            "num_chunks": int(
                run.get("expected_chunk_count") or doc.get("num_chunks") or 0
            ),
            "status": "completed",
        }
    elif status == TaskStatus.FAILED:
        # Safe stored message only — never raw exception text.
        response.error = doc.get("error_message") or "Indexing failed"

    return response


@router.get("/{doc_id}/source")
def get_document_source(doc_id: str, job_store: JobStore = Depends(get_job_store)):
    """Download the normalized page-addressable PDF for a document.

    Available only after document lookup and verification of an accepted
    published run plus an existing server-owned normalized file (404/409
    otherwise). DOCX uploads download as their normalized PDF — the form all
    citations refer to. No authentication/ACL subsystem is added or claimed.
    """
    path = job_store.resolve_source_download(doc_id)
    return FileResponse(path, media_type="application/pdf", filename=f"{doc_id}.pdf")


@router.get("/{doc_id}", response_model=DocumentInfo)
def get_document(doc_id: str, job_store: JobStore = Depends(get_job_store)):
    """Get one document's metadata (the upload response's document_url)."""
    meta = job_store.get_document(doc_id)
    if meta is None:
        raise DocumentNotFoundError(f"Document {doc_id} not found")
    return _to_document_info(doc_id, meta)
