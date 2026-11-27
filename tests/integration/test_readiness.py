"""Readiness against real Redis/Qdrant (integration).

Proves the production check functions succeed against live services and fail
closed — per-component, bounded — when a dependency is unreachable. The LLM
and model checks are substituted (unit-tested in tests/unit/test_health.py);
these tests cover the two networked infrastructure components.
"""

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


def _infra_checks(redis_url: str, qdrant_url: str) -> dict:
    from app.config import Settings

    cfg = Settings(
        _env_file=None, REDIS_URL=redis_url, QDRANT_URL=qdrant_url
    )
    checks = default_readiness_checks(cfg)
    return {"redis": checks["redis"], "qdrant": checks["qdrant"]}


def test_real_redis_and_qdrant_are_ready(integration_services):
    checks = _infra_checks(
        integration_services["redis_url"], integration_services["qdrant_url"]
    )
    ok, components = build_readiness_checker(checks)()

    assert ok is True
    assert components == {"redis": {"ok": True}, "qdrant": {"ok": True}}


def test_unreachable_redis_fails_closed_with_component_detail(integration_services):
    checks = _infra_checks(
        "redis://localhost:1/15",  # nothing listens here
        integration_services["qdrant_url"],
    )
    ok, components = build_readiness_checker(checks)()

    assert ok is False
    assert components["redis"]["ok"] is False
    assert components["redis"]["detail"]  # exception type name, never a message
    assert components["qdrant"] == {"ok": True}


def test_readiness_route_aggregates_real_services(integration_services):
    checks = _infra_checks(
        integration_services["redis_url"], integration_services["qdrant_url"]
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
