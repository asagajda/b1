"""Redis-backed document/run lifecycle records and upload idempotency reservations.

Redis is the source of truth for the upload/job/idempotency lifecycle; Qdrant
holds only searchable chunk payloads. Records:

- ``doc:{doc_id}:meta``   — document record (status, paths, fingerprints, runs)
- ``documents:set``       — all known document IDs
- ``doc:{doc_id}:runs``   — run IDs belonging to a document
- ``run:{run_id}:meta``   — one indexing attempt (status, expected count, task)
- ``task:{task_id}``      — task existence index → doc_id (unknown task = 404)
- ``idem:{key}``          — atomic SET NX reservation carrying replay state

Safe failure codes (never raw exception text) are stored on records.
"""

import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import redis
from typing import cast

from app.api.errors import (
    DocumentNotFoundError,
    DocumentNotReadyError,
    IdempotencyConflictError,
    IndexConfigChangedError,
    ReindexRequiredError,
)
from app.config import settings

logger = logging.getLogger(__name__)

# Attempt bound for recovery requeues (single-worker assumption; production
# hardening would make this a lease/fencing concern).
MAX_INDEX_ATTEMPTS = 3

# Run lifecycle: queued -> running -> persisted -> published | failed
RUN_QUEUED = "queued"
RUN_RUNNING = "running"
RUN_PERSISTED = "persisted"
RUN_PUBLISHED = "published"
RUN_FAILED = "failed"

# Document statuses (public)
DOC_PENDING = "pending"
DOC_PROCESSING = "processing"
DOC_COMPLETED = "completed"
DOC_FAILED = "failed"

# Safe error codes stored in records
ERR_TASK_SUBMISSION_FAILED = "TASK_SUBMISSION_FAILED"
ERR_INDEX_COUNT_MISMATCH = "INDEX_COUNT_MISMATCH"
ERR_RUN_ATTEMPTS_EXHAUSTED = "RUN_ATTEMPTS_EXHAUSTED"
ERR_RUN_SUPERSEDED = "RUN_SUPERSEDED"
ERR_INTERNAL = "INTERNAL_ERROR"

_RESERVATION_FIELDS = ("request_fingerprint", "doc_id", "task_id", "run_id", "title")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Reservation:
    """Outcome of an atomic idempotency reservation attempt."""

    won: bool
    request_fingerprint: str
    doc_id: str
    task_id: str
    run_id: str
    title: str


def encode_reservation(
    *, request_fingerprint: str, doc_id: str, task_id: str, run_id: str, title: str
) -> str:
    """Canonical JSON reservation value — everything a replay response needs."""
    return json.dumps(
        {
            "request_fingerprint": request_fingerprint,
            "doc_id": doc_id,
            "task_id": task_id,
            "run_id": run_id,
            "title": title,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def parse_reservation(raw: str) -> dict | None:
    """Parse a stored reservation; None when corrupted or incomplete."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if any(not isinstance(data.get(field), str) for field in _RESERVATION_FIELDS):
        return None
    return {field: data[field] for field in _RESERVATION_FIELDS}


def _reservation_from_existing(
    raw: str, request_fingerprint: str, reserve_key: str
) -> "Reservation":
    """Replay/conflict decision for an already-held reservation."""
    existing = parse_reservation(raw)
    if existing is None:
        logger.error(
            "Unreadable idempotency reservation for key hash prefix %.12s", reserve_key
        )
        raise IdempotencyConflictError(
            "Idempotency reservation is unreadable; retry with a new key"
        )
    if existing["request_fingerprint"] != request_fingerprint:
        raise IdempotencyConflictError()
    return Reservation(False, **existing)


# Atomic upload initialization: reservation gate + document/run/task records
# in ONE Lua script, so a crash or disconnect can never leave a reservation
# pointing at a missing document (or vice versa). Pre-flight type checks run
# BEFORE any write: a corrupted target key fails the whole script with zero
# partial state (Redis does not roll back mid-script errors). This is an
# atomicity boundary for one upload — not a distributed outbox or fencing.
_INITIALIZE_UPLOAD_LUA = """
local expected = {'string', 'hash', 'set', 'hash', 'set', 'string'}
for i = 1, #KEYS do
  local t = redis.call('TYPE', KEYS[i]).ok
  if t ~= 'none' and t ~= expected[i] then
    return redis.error_reply('WRONGTYPE initialization target: ' .. KEYS[i])
  end
end
if redis.call('SET', KEYS[1], ARGV[1], 'NX') == false then
  return {0, redis.call('GET', KEYS[1])}
end
local function hset_flat(key, json_blob)
  local mapping = cjson.decode(json_blob)
  local pairs_flat = {}
  for k, v in pairs(mapping) do
    pairs_flat[#pairs_flat + 1] = k
    pairs_flat[#pairs_flat + 1] = v
  end
  redis.call('HSET', key, unpack(pairs_flat))
end
hset_flat(KEYS[2], ARGV[2])
redis.call('SADD', KEYS[3], ARGV[4])
hset_flat(KEYS[4], ARGV[3])
redis.call('SADD', KEYS[5], ARGV[5])
redis.call('SET', KEYS[6], ARGV[4])
return {1, ARGV[1]}
"""


def _document_mapping(
    *,
    title: str,
    file_path: str,
    file_size: int,
    source_sha256: str,
    index_fingerprint: str,
    task_id: str,
    run_id: str,
    normalized_pdf_path: str,
    canonical_text_path: str,
) -> dict:
    now = _utcnow()
    return {
        "title": title,
        "status": DOC_PENDING,
        "created_at": now,
        "updated_at": now,
        "file_path": file_path,
        "file_size": str(file_size),
        "normalized_pdf_path": normalized_pdf_path,
        "canonical_text_path": canonical_text_path,
        "source_sha256": source_sha256,
        "index_fingerprint": index_fingerprint,
        "task_id": task_id,
        "current_run_id": run_id,
        "accepted_run_id": "",
        "error_code": "",
        "error_message": "",
    }


def _run_mapping(*, run_id: str, doc_id: str, attempt: int, task_id: str) -> dict:
    now = _utcnow()
    return {
        "run_id": run_id,
        "doc_id": doc_id,
        "attempt": str(attempt),
        "status": RUN_QUEUED,
        "expected_chunk_count": "",
        "task_id": task_id,
        "submitted_at": "",
        "created_at": now,
        "updated_at": now,
        "error_code": "",
        "error_message": "",
    }


class JobStore:
    """Document/run/idempotency records in Redis (dependency-injectable)."""

    def __init__(self, redis_url: str | None = None):
        self.client = redis.Redis.from_url(
            redis_url or settings.redis_url,
            decode_responses=True,
            socket_timeout=settings.redis_socket_timeout_seconds,
            socket_connect_timeout=settings.redis_connect_timeout_seconds,
        )

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    def create_document(
        self,
        *,
        doc_id: str,
        title: str,
        file_path: str,
        file_size: int,
        source_sha256: str,
        index_fingerprint: str,
        task_id: str,
        run_id: str,
        normalized_pdf_path: str,
        canonical_text_path: str,
    ) -> None:
        pipe = self.client.pipeline()
        pipe.hset(
            f"doc:{doc_id}:meta",
            mapping=_document_mapping(
                title=title,
                file_path=file_path,
                file_size=file_size,
                source_sha256=source_sha256,
                index_fingerprint=index_fingerprint,
                task_id=task_id,
                run_id=run_id,
                normalized_pdf_path=normalized_pdf_path,
                canonical_text_path=canonical_text_path,
            ),
        )
        pipe.sadd("documents:set", doc_id)
        pipe.execute()

    def get_document(self, doc_id: str) -> dict | None:
        # redis-py stubs type sync methods as Awaitable[T] | T; this client is
        # always the synchronous one.
        meta = cast(dict, self.client.hgetall(f"doc:{doc_id}:meta"))
        return meta or None

    def get_documents(self, doc_ids: list[str]) -> dict[str, dict]:
        """Pipeline-read many document records (list endpoints)."""
        if not doc_ids:
            return {}
        pipe = self.client.pipeline()
        for doc_id in doc_ids:
            pipe.hgetall(f"doc:{doc_id}:meta")
        results = pipe.execute()
        return {doc_id: meta for doc_id, meta in zip(doc_ids, results) if meta}

    def list_documents(self) -> list[str]:
        return sorted(cast("set[str]", self.client.smembers("documents:set")))

    def update_document(self, doc_id: str, **fields) -> None:
        fields["updated_at"] = _utcnow()
        self.client.hset(
            f"doc:{doc_id}:meta", mapping={k: str(v) for k, v in fields.items()}
        )

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def create_run(self, *, run_id: str, doc_id: str, attempt: int, task_id: str) -> None:
        pipe = self.client.pipeline()
        pipe.hset(
            f"run:{run_id}:meta",
            mapping=_run_mapping(run_id=run_id, doc_id=doc_id, attempt=attempt, task_id=task_id),
        )
        pipe.sadd(f"doc:{doc_id}:runs", run_id)
        pipe.set(f"task:{task_id}", doc_id)
        pipe.execute()

    def get_run(self, run_id: str) -> dict | None:
        meta = cast(dict, self.client.hgetall(f"run:{run_id}:meta"))
        return meta or None

    def update_run(self, run_id: str, **fields) -> None:
        fields["updated_at"] = _utcnow()
        self.client.hset(
            f"run:{run_id}:meta", mapping={k: str(v) for k, v in fields.items()}
        )

    def mark_submitted(self, run_id: str) -> None:
        """Record that the run's task was accepted by the broker."""
        self.update_run(run_id, submitted_at=_utcnow())

    def publish_run(self, *, doc_id: str, run_id: str) -> bool:
        """Guarded persisted→published transition plus document acceptance.

        Returns False when the run is no longer the document's current run or
        is not in the persisted state (superseded/duplicate delivery).
        """
        doc = self.get_document(doc_id)
        run = self.get_run(run_id)
        if not doc or not run:
            return False
        if doc.get("current_run_id") != run_id or run.get("status") != RUN_PERSISTED:
            return False
        now = _utcnow()
        pipe = self.client.pipeline()
        pipe.hset(f"run:{run_id}:meta", mapping={"status": RUN_PUBLISHED, "updated_at": now})
        pipe.hset(
            f"doc:{doc_id}:meta",
            mapping={
                "accepted_run_id": run_id,
                "status": DOC_COMPLETED,
                "num_chunks": run.get("expected_chunk_count", ""),
                "error_code": "",
                "error_message": "",
                "updated_at": now,
            },
        )
        pipe.execute()
        return True

    def fail_run(self, *, run_id: str, doc_id: str, code: str, message: str) -> None:
        """Mark a run failed with a safe code; the document is marked failed
        only when this run is still its current run (a superseded run's
        failure must not clobber the replacement)."""
        now = _utcnow()
        pipe = self.client.pipeline()
        pipe.hset(
            f"run:{run_id}:meta",
            mapping={"status": RUN_FAILED, "error_code": code, "error_message": message, "updated_at": now},
        )
        doc = self.get_document(doc_id)
        if doc and doc.get("current_run_id") == run_id:
            pipe.hset(
                f"doc:{doc_id}:meta",
                mapping={"status": DOC_FAILED, "error_code": code, "error_message": message, "updated_at": now},
            )
        pipe.execute()

    # ------------------------------------------------------------------
    # Idempotency reservations
    # ------------------------------------------------------------------

    def reserve(
        self,
        *,
        reserve_key: str,
        request_fingerprint: str,
        doc_id: str,
        task_id: str,
        run_id: str,
        title: str,
    ) -> Reservation:
        """Atomic SET NX reservation. The stored value carries the IDs a
        replay must return, so replays never depend on later metadata."""
        key = f"idem:{reserve_key}"
        value = encode_reservation(
            request_fingerprint=request_fingerprint,
            doc_id=doc_id,
            task_id=task_id,
            run_id=run_id,
            title=title,
        )
        if self.client.set(key, value, nx=True):
            return Reservation(True, request_fingerprint, doc_id, task_id, run_id, title)

        return _reservation_from_existing(
            cast(str, self.client.get(key) or ""), request_fingerprint, reserve_key
        )

    def initialize_upload(
        self,
        *,
        reserve_key: str,
        request_fingerprint: str,
        doc_id: str,
        task_id: str,
        run_id: str,
        title: str,
        file_path: str,
        file_size: int,
        source_sha256: str,
        index_fingerprint: str,
        normalized_pdf_path: str,
        canonical_text_path: str,
    ) -> Reservation:
        """Atomic reservation + document/run/task-index initialization.

        One Lua script: either the reservation AND every record exist, or
        nothing does — a retry can never receive IDs whose document or
        original status URL is missing. Replay/conflict semantics match
        reserve(). Atomicity boundary for one upload only (no outbox/fencing).
        """
        value = encode_reservation(
            request_fingerprint=request_fingerprint,
            doc_id=doc_id,
            task_id=task_id,
            run_id=run_id,
            title=title,
        )
        document = _document_mapping(
            title=title,
            file_path=file_path,
            file_size=file_size,
            source_sha256=source_sha256,
            index_fingerprint=index_fingerprint,
            task_id=task_id,
            run_id=run_id,
            normalized_pdf_path=normalized_pdf_path,
            canonical_text_path=canonical_text_path,
        )
        run = _run_mapping(run_id=run_id, doc_id=doc_id, attempt=1, task_id=task_id)
        # redis-py stubs type eval as Awaitable[str] | str; this client is
        # always the synchronous one and the script returns a 2-element array.
        result = cast(
            list,
            self.client.eval(
                _INITIALIZE_UPLOAD_LUA,
                6,
                f"idem:{reserve_key}",
                f"doc:{doc_id}:meta",
                "documents:set",
                f"run:{run_id}:meta",
                f"doc:{doc_id}:runs",
                f"task:{task_id}",
                value,
                json.dumps(document, ensure_ascii=False),
                json.dumps(run, ensure_ascii=False),
                doc_id,
                run_id,
            ),
        )
        if int(result[0]) == 1:
            return Reservation(True, request_fingerprint, doc_id, task_id, run_id, title)
        return _reservation_from_existing(
            cast(str, result[1] or ""), request_fingerprint, reserve_key
        )

    def release_reservation(self, reserve_key: str) -> None:
        """Drop a reservation (auto-key failed-submission takeover only)."""
        self.client.delete(f"idem:{reserve_key}")

    # ------------------------------------------------------------------
    # Task existence index
    # ------------------------------------------------------------------

    def get_doc_id_for_task(self, task_id: str) -> str | None:
        return cast("str | None", self.client.get(f"task:{task_id}"))

    # ------------------------------------------------------------------
    # Query gating
    # ------------------------------------------------------------------

    def resolve_queryable_run(self, doc_id: str, *, current_fingerprint: str) -> str:
        """Return the accepted published run_id or raise the precise 4xx.

        Legacy documents (indexed before run publication existed) and stale
        fingerprints are rejected explicitly — never silently queried.
        """
        doc = self.get_document(doc_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document {doc_id} not found")

        accepted = doc.get("accepted_run_id") or ""
        if not accepted:
            status = doc.get("status", "")
            if status in (DOC_PENDING, DOC_PROCESSING):
                raise DocumentNotReadyError()
            if status == DOC_FAILED:
                raise DocumentNotReadyError(
                    f"Document indexing failed: {doc.get('error_message') or 'unknown error'}"
                )
            raise ReindexRequiredError()

        run = self.get_run(accepted)
        if run is None or run.get("status") != RUN_PUBLISHED:
            raise ReindexRequiredError()

        if doc.get("index_fingerprint") != current_fingerprint:
            raise IndexConfigChangedError()
        return accepted

    def resolve_source_download(self, doc_id: str) -> str:
        """Return the normalized-source path for download or raise the precise 4xx.

        Gate: existing document → accepted published run → existing
        server-owned normalized file. The index fingerprint is deliberately
        NOT consulted: downloading your own source does not depend on index
        compatibility. No authentication/ACL is added or claimed here.
        """
        doc = self.get_document(doc_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document {doc_id} not found")

        accepted = doc.get("accepted_run_id") or ""
        if not accepted:
            status = doc.get("status", "")
            if status in (DOC_PENDING, DOC_PROCESSING):
                raise DocumentNotReadyError()
            if status == DOC_FAILED:
                raise DocumentNotReadyError(
                    f"Document indexing failed: {doc.get('error_message') or 'unknown error'}"
                )
            raise ReindexRequiredError()

        run = self.get_run(accepted)
        if run is None or run.get("status") != RUN_PUBLISHED:
            raise ReindexRequiredError()

        path = doc.get("normalized_pdf_path") or ""
        if not path or not os.path.isfile(path):
            raise DocumentNotFoundError("Normalized source not found")
        return path


_default_store: JobStore | None = None


def get_job_store() -> JobStore:
    """FastAPI dependency: lazy process-wide JobStore singleton."""
    global _default_store
    if _default_store is None:
        _default_store = JobStore()
    return _default_store


def new_id() -> str:
    return str(uuid.uuid4())
