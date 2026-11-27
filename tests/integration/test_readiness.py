"""Readiness against real Redis/Qdrant (integration).

Proves the production check functions succeed against live services and fail
closed — per-component, bounded — when a dependency is unreachable or the
configured collection is missing/incompatible. The LLM and model checks are
substituted (unit-tested in tests/unit/test_health.py); these tests cover the
two networked infrastructure components.
"""

import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.errors import register_error_handlers
from app.api.health import (
    build_readiness_checker,
    default_readiness_checks,
    get_readiness_checker,
    router,
)

pytestmark = pytest.mark.integration


def _infra_checks(redis_url: str, qdrant_url: str, collection: str = "documents") -> dict:
    from app.config import Settings

    cfg = Settings(
        _env_file=None,
        REDIS_URL=redis_url,
        QDRANT_URL=qdrant_url,
        QDRANT_COLLECTION=collection,
    )
    checks = default_readiness_checks(cfg)
    return {"redis": checks["redis"], "qdrant": checks["qdrant"]}


@pytest.fixture()
def compatible_collection(integration_services):
    """A real collection matching the current settings, deleted afterwards."""
    from app.services.vector_store import VectorStore

    name = f"test_docs_{uuid.uuid4().hex[:12]}"
    store = VectorStore(url=integration_services["qdrant_url"], collection=name)
    store.ensure_collection()
    yield name
    store.client.delete_collection(name)
    store.client.close()


def test_real_redis_and_qdrant_are_ready(integration_services, compatible_collection):
    checks = _infra_checks(
        integration_services["redis_url"],
        integration_services["qdrant_url"],
        collection=compatible_collection,
    )
    ok, components = build_readiness_checker(checks)()

    assert ok is True
    assert components == {"redis": {"ok": True}, "qdrant": {"ok": True}}


def test_unreachable_redis_fails_closed_with_component_detail(integration_services):
    checks = _infra_checks(
        "redis://localhost:1/15",  # nothing listens here
        integration_services["qdrant_url"],
        # An explicitly absent collection keeps the qdrant component
        # deterministic in every environment (dev `documents` may exist).
        collection=f"test_docs_absent_{uuid.uuid4().hex[:12]}",
    )
    ok, components = build_readiness_checker(checks)()

    assert ok is False
    assert components["redis"]["ok"] is False
    assert components["redis"]["detail"]  # exception type name, never a message
    # The configured collection does not exist either; both fail closed.
    assert components["qdrant"]["ok"] is False


def test_missing_collection_is_not_ready(integration_services):
    checks = _infra_checks(
        integration_services["redis_url"],
        integration_services["qdrant_url"],
        collection=f"test_docs_absent_{uuid.uuid4().hex[:12]}",
    )
    ok, components = build_readiness_checker(checks)()

    assert ok is False
    assert components["qdrant"]["ok"] is False
    # Read-only probe: the missing collection was not created as a side effect.
    from qdrant_client import QdrantClient

    client = QdrantClient(url=integration_services["qdrant_url"], timeout=5)
    try:
        names = [c.name for c in client.get_collections().collections]
    finally:
        client.close()
    assert not any(n.startswith("test_docs_absent_") for n in names)


def test_incompatible_collection_is_not_ready(integration_services):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    name = f"test_docs_bad_{uuid.uuid4().hex[:12]}"
    client = QdrantClient(url=integration_services["qdrant_url"], timeout=5)
    client.create_collection(
        collection_name=name,
        vectors_config={"dense": VectorParams(size=8, distance=Distance.COSINE)},
    )
    try:
        checks = _infra_checks(
            integration_services["redis_url"],
            integration_services["qdrant_url"],
            collection=name,
        )
        ok, components = build_readiness_checker(checks)()
        assert ok is False
        assert components["qdrant"]["ok"] is False
    finally:
        client.delete_collection(name)
        client.close()


def test_collection_without_payload_indexes_is_not_ready(integration_services):
    from app.config import settings
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    name = f"test_docs_noindex_{uuid.uuid4().hex[:12]}"
    client = QdrantClient(url=integration_services["qdrant_url"], timeout=5)
    # Compatible vectors but none of the required payload indexes.
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": VectorParams(size=settings.embedding_dim, distance=Distance.COSINE)
        },
    )
    try:
        checks = _infra_checks(
            integration_services["redis_url"],
            integration_services["qdrant_url"],
            collection=name,
        )
        ok, components = build_readiness_checker(checks)()
        assert ok is False
        assert components["qdrant"]["ok"] is False
    finally:
        client.delete_collection(name)
        client.close()


def test_unreachable_qdrant_is_not_ready(integration_services):
    checks = _infra_checks(
        integration_services["redis_url"],
        "http://localhost:1",  # nothing listens here
    )
    ok, components = build_readiness_checker(checks)()

    assert ok is False
    assert components["qdrant"]["ok"] is False
    assert components["redis"] == {"ok": True}


def test_readiness_route_aggregates_real_services(integration_services, compatible_collection):
    checks = _infra_checks(
        integration_services["redis_url"],
        integration_services["qdrant_url"],
        collection=compatible_collection,
    )
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(router)
    app.dependency_overrides[get_readiness_checker] = lambda: build_readiness_checker(
        checks
    )
    client = TestClient(app)

    response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"

    broken = _infra_checks("redis://localhost:1/15", integration_services["qdrant_url"])
    app.dependency_overrides[get_readiness_checker] = lambda: build_readiness_checker(
        broken
    )
    response = client.get("/health/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["components"]["redis"]["ok"] is False
    assert response.headers["Retry-After"] == "5"
