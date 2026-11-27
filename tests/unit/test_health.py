"""Health endpoint contract: dependency-free liveness, bounded readiness.

Readiness aggregates named checks (Redis/Qdrant/model metadata/LLM provider
metadata) that run concurrently with a per-check timeout. It never generates
text and never loads models on demand. Unit tests use fake checks; the real
Redis/Qdrant checks are exercised in tests/integration/test_readiness.py.
"""

import time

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


def _client(checker) -> TestClient:
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(router)
    app.dependency_overrides[get_readiness_checker] = lambda: checker
    return TestClient(app)


def _ok():
    return None


# ---------------------------------------------------------------------------
# Liveness
# ---------------------------------------------------------------------------


def test_liveness_has_no_dependencies():
    def forbidden_checker():
        raise AssertionError("liveness must never consult dependencies")

    client = _client(forbidden_checker)
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Readiness aggregation
# ---------------------------------------------------------------------------


def test_readiness_all_ok_returns_200_without_retry_after():
    checker = build_readiness_checker({"redis": _ok, "qdrant": _ok})
    response = _client(checker).get("/health/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["components"] == {
        "redis": {"ok": True},
        "qdrant": {"ok": True},
    }
    assert "retry-after" not in response.headers


def test_readiness_failure_returns_503_per_component_status_and_retry_after():
    canary = "canary-secret-detail"

    def broken():
        raise RuntimeError(canary)

    checker = build_readiness_checker({"redis": _ok, "qdrant": broken})
    response = _client(checker).get("/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["components"]["redis"] == {"ok": True}
    # Detail carries the exception TYPE name only — never the message.
    assert body["components"]["qdrant"] == {"ok": False, "detail": "RuntimeError"}
    assert canary not in response.text
    assert response.headers["Retry-After"] == "5"


def test_slow_check_is_bounded_by_per_check_timeout():
    def hang():
        time.sleep(5)

    checker = build_readiness_checker({"redis": hang}, per_check_timeout=0.2)
    start = time.monotonic()
    ok, components = checker()
    elapsed = time.monotonic() - start

    assert ok is False
    assert components["redis"] == {"ok": False, "detail": "timeout"}
    assert elapsed < 2.0  # 5s hang bounded to the per-check timeout


def test_checks_run_concurrently():
    def slow():
        time.sleep(0.3)

    checker = build_readiness_checker(
        {"a": slow, "b": slow, "c": slow}, per_check_timeout=2.0
    )
    start = time.monotonic()
    ok, components = checker()
    elapsed = time.monotonic() - start

    assert ok is True
    assert all(c == {"ok": True} for c in components.values())
    assert elapsed < 0.6  # concurrent: ~0.3s, not the 0.9s serial sum


def test_check_raising_base_exception_is_still_a_component_failure():
    def weird():
        raise ValueError("deterministic")

    checker = build_readiness_checker({"redis": weird})
    ok, components = checker()
    assert ok is False
    assert components["redis"]["detail"] == "ValueError"


# ---------------------------------------------------------------------------
# Default check composition (no network except the injectable LLM probe)
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _cfg(**overrides):
    from app.config import Settings

    return Settings(_env_file=None, **overrides)


def test_default_checks_include_redis_qdrant_models_llm():
    checks = default_readiness_checks(_cfg())
    assert set(checks) == {"redis", "qdrant", "models", "llm"}


def test_llm_check_ollama_probes_model_metadata_not_generation():
    calls = []

    def http_get(url, timeout):
        calls.append((url, timeout))
        return _FakeHTTPResponse(200, {"models": [{"name": "qwen2.5:7b"}]})

    checks = default_readiness_checks(_cfg(LLM_MODEL="qwen2.5:7b"), http_get=http_get)
    checks["llm"]()  # must not raise

    assert calls == [("http://localhost:11434/api/tags", 2.0)]


def test_llm_check_ollama_reports_missing_model():
    def http_get(url, timeout):
        return _FakeHTTPResponse(200, {"models": [{"name": "other:1b"}]})

    checks = default_readiness_checks(_cfg(LLM_MODEL="qwen2.5:7b"), http_get=http_get)
    with pytest.raises(Exception, match="model_not_pulled"):
        checks["llm"]()


def test_llm_check_ollama_transport_failure_is_component_failure():
    import httpx

    def http_get(url, timeout):
        raise httpx.ConnectError("refused")

    checks = default_readiness_checks(_cfg(), http_get=http_get)
    ok, components = build_readiness_checker(checks)()
    assert ok is False
    assert components["llm"] == {"ok": False, "detail": "ConnectError"}


def test_llm_check_openai_compatible_never_touches_network():
    def forbidden_http_get(url, timeout):
        raise AssertionError("hosted providers are never called by health checks")

    checks = default_readiness_checks(
        _cfg(LLM_PROVIDER="openai-compatible", LLM_API_KEY="sk-test"),
        http_get=forbidden_http_get,
    )
    checks["llm"]()  # key configured -> ok without any network call


def test_models_check_reads_loaded_flags_only():
    from app.services.search import embedding_service
    from app.services.sparse_encoder import sparse_encoder

    checks = default_readiness_checks(_cfg())
    # In the unit environment no models are preloaded, so the models
    # component reports not-ready instead of loading anything.
    ok, components = build_readiness_checker(
        {"models": checks["models"]}
    )()
    assert embedding_service.loaded is False
    assert sparse_encoder.loaded is False
    assert ok is False
    assert components["models"]["ok"] is False


def test_readiness_output_never_contains_api_key():
    canary = "sk-canary-7f3d9e2b-secret"
    checks = default_readiness_checks(
        _cfg(LLM_PROVIDER="openai-compatible", LLM_API_KEY=canary)
    )
    response = _client(build_readiness_checker(checks)).get("/health/ready")
    assert canary not in response.text
    # The openai-compatible llm component reports key-configured without
    # any hosted network call; infra components fail closed in this env.
    assert response.json()["components"]["llm"] == {"ok": True}


# ---------------------------------------------------------------------------
# Qdrant readiness: read-only index compatibility probe
# ---------------------------------------------------------------------------


def test_qdrant_check_probes_index_compatibility_read_only():
    calls = []

    class FakeStore:
        def __init__(self, url, collection, timeout):
            calls.append(("init", url, collection, timeout))

        def ensure_collection(self):
            raise AssertionError("readiness must never create or mutate")

        def check_index_compatibility(self, **kwargs):
            calls.append(("probe", kwargs))

    checks = default_readiness_checks(_cfg(), vector_store_factory=FakeStore)
    checks["qdrant"]()  # compatible -> no raise

    assert calls[0][0] == "init"
    assert calls[1] == (
        "probe",
        {"embedding_dim": 768, "sparse_idf_modifier": True},
    )


@pytest.mark.parametrize(
    "failure",
    [
        # Missing collection (Qdrant answers 404)
        Exception("UnexpectedResponse: 404"),
        # Incompatible dense/sparse configuration
        Exception("IndexConfigChangedError: dimension"),
        # Missing payload index
        Exception("IndexConfigChangedError: payload index"),
        # Unreachable Qdrant
        Exception("ResponseHandlingException: connect"),
    ],
    ids=["missing_collection", "incompatible_vectors", "missing_payload_index", "unreachable"],
)
def test_qdrant_component_fails_closed(failure):
    class FakeStore:
        def __init__(self, url, collection, timeout):
            pass

        def check_index_compatibility(self, **kwargs):
            raise failure

    checks = default_readiness_checks(_cfg(), vector_store_factory=FakeStore)
    ok, components = build_readiness_checker({"qdrant": checks["qdrant"]})()

    assert ok is False
    assert components["qdrant"]["ok"] is False
    assert components["qdrant"]["detail"]  # type name only, never a message
