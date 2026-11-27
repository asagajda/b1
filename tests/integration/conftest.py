"""Integration fixtures: real Redis and Qdrant with hard isolation guarantees.

Safety contract:
- Redis: a dedicated logical DB (default 15). The fixture FLUSHES it, so the
  URL is rejected outright if it points at the app's databases (0 = metadata +
  broker, 1 = results). Never point this at the developer's databases.
- Qdrant: a per-test collection named ``test_docs_<uuid>`` that is deleted in
  teardown. The shared ``documents`` collection is never touched.
- Required-skip prevention: unreachable services FAIL the session with an
  actionable message instead of skipping (CI must never silently pass).

No global environment mutation: stores are dependency-injected so unit and
integration tests can share one pytest process without fighting over the
``settings`` singleton.
"""

import os
import uuid

import pytest

INTEGRATION_REDIS_URL = os.environ.get("INTEGRATION_REDIS_URL", "redis://localhost:6379/15")
INTEGRATION_QDRANT_URL = os.environ.get("INTEGRATION_QDRANT_URL", "http://localhost:6333")

_APP_REDIS_DBS = {0, 1}


def _redis_db(url: str) -> int:
    tail = url.rstrip("/").rsplit("/", 1)[-1]
    return int(tail) if tail.isdigit() else 0


@pytest.fixture(scope="session")
def integration_services() -> dict:
    import redis as redis_lib
    from qdrant_client import QdrantClient

    db = _redis_db(INTEGRATION_REDIS_URL)
    if db in _APP_REDIS_DBS:
        pytest.fail(
            f"INTEGRATION_REDIS_URL selects logical DB {db}, which the app uses; "
            "integration fixtures flush their DB. Use a disposable DB (default 15)."
        )
    try:
        redis_lib.Redis.from_url(
            INTEGRATION_REDIS_URL, socket_connect_timeout=2, socket_timeout=2
        ).ping()
    except Exception as exc:
        pytest.fail(
            f"Required integration Redis unavailable at {INTEGRATION_REDIS_URL}: {exc}. "
            "Integration tests are mandatory and must not be skipped."
        )
    try:
        QdrantClient(url=INTEGRATION_QDRANT_URL, timeout=2).get_collections()
    except Exception as exc:
        pytest.fail(
            f"Required integration Qdrant unavailable at {INTEGRATION_QDRANT_URL}: {exc}. "
            "Integration tests are mandatory and must not be skipped."
        )
    return {"redis_url": INTEGRATION_REDIS_URL, "qdrant_url": INTEGRATION_QDRANT_URL}


@pytest.fixture()
def job_store(integration_services):
    """JobStore bound to the disposable logical DB, flushed before and after."""
    from app.services.job_store import JobStore

    store = JobStore(redis_url=integration_services["redis_url"])
    store.client.flushdb()
    yield store
    store.client.flushdb()
    store.client.close()


@pytest.fixture()
def vector_store(integration_services):
    """VectorStore bound to a fresh per-test collection, deleted in teardown."""
    from app.services.vector_store import VectorStore

    collection = f"test_docs_{uuid.uuid4().hex[:12]}"
    store = VectorStore(url=integration_services["qdrant_url"], collection=collection)
    store.ensure_collection()
    yield store
    store.client.delete_collection(collection)
    store.client.close()
