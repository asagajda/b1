"""Celery application configuration."""

import logging

from celery import Celery
from celery.signals import worker_ready

from app.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    "doc_qa",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=600,       # 10 minutes max per task
    task_soft_time_limit=540,  # soft limit 9 minutes
    # Idempotent execution: acknowledge only after the task returns, and
    # redeliver when a worker is lost mid-task. run_indexing's guards make
    # duplicate redelivery of published/superseded runs a no-op.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    # Single-worker assumption: one task at a time, no prefetch hoarding.
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=10,  # restart worker after 10 tasks to free memory
)

# Register task modules (autodiscover only looks for a "tasks" module per package)
celery_app.conf.include = ["app.tasks.indexing"]

INDEX_TASK_NAME = "app.tasks.indexing.index_document"


def submit_index_task(*, task_id: str, doc_id: str, run_id: str, file_path: str, title: str) -> None:
    """Submit an indexing task by name with a precomputed task_id.

    send_task by name lets API modules dispatch without importing the task
    module (which pulls the heavy ML stack). The precomputed task_id is what
    makes idempotent replays return complete, stable IDs.
    """
    celery_app.send_task(
        INDEX_TASK_NAME,
        args=[doc_id, run_id, file_path, title],
        task_id=task_id,
    )


@worker_ready.connect
def _recover_on_worker_start(sender=None, **kwargs) -> None:
    """Run single-worker startup recovery once the worker can accept tasks.

    Attached to the worker lifecycle (not FastAPI lifespan) because recovery
    requeues broker work. Failures are logged; the worker still boots so
    liveness stays independent of data-plane state.
    """
    try:
        from app.tasks.indexing import recover_with_production_stores

        report = recover_with_production_stores()
        logger.info(f"Startup recovery report: {report}")
    except Exception:
        logger.exception("Startup recovery failed")
