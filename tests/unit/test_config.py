from pathlib import Path

import pytest

from app.config import Settings
from app.eval.config import EvalSettings

ROOT = Path(__file__).resolve().parents[2]


def test_settings_reads_aliases_and_coerces_types(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "777")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.25")
    monkeypatch.setenv("FUSION_METHOD", "dbsf")

    parsed = Settings(_env_file=None)

    assert parsed.chunk_size == 777
    assert parsed.llm_temperature == 0.25
    assert parsed.fusion_method == "dbsf"


def example_keys():
    result = set()
    for raw_line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            result.add(line.removeprefix("export ").partition("=")[0].strip())
    return result


def test_env_example_covers_all_current_settings():
    keys = example_keys()
    missing = {
        field.alias or name.upper()
        for model in (Settings, EvalSettings)
        for name, field in model.model_fields.items()
    } - keys

    assert missing == set()


def test_docx_and_ocr_settings_defaults_and_bounds():
    parsed = Settings(_env_file=None)

    assert parsed.docx_convert_timeout_seconds == 120
    assert parsed.ocr_enabled is True
    assert parsed.ocr_dpi == 300
    assert parsed.ocr_languages == "rus+eng"
    assert parsed.ocr_page_timeout_seconds == 30

    with pytest.raises(Exception):
        Settings(_env_file=None, OCR_DPI=10)  # below the bounded minimum
    with pytest.raises(Exception):
        Settings(_env_file=None, OCR_DPI=2400)  # above the bounded maximum
    with pytest.raises(Exception):
        Settings(_env_file=None, DOCX_CONVERT_TIMEOUT_SECONDS=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, OCR_PAGE_TIMEOUT_SECONDS=-1)
    with pytest.raises(Exception):
        Settings(_env_file=None, OCR_LANGUAGES="")


def test_provider_and_reliability_settings_defaults():
    parsed = Settings(_env_file=None)

    assert parsed.llm_provider == "ollama"
    assert parsed.llm_api_key.get_secret_value() == ""
    assert parsed.llm_request_timeout_seconds == 60
    assert parsed.qa_max_concurrent == 1
    assert parsed.qa_queue_timeout_seconds == 30
    assert parsed.qa_deadline_seconds == 120
    assert parsed.retry_max_attempts == 3
    assert parsed.retry_base_delay_seconds == 0.5
    assert parsed.retry_max_delay_seconds == 4.0


def test_unsupported_provider_and_fusion_values_fail_fast():
    with pytest.raises(Exception):
        Settings(_env_file=None, LLM_PROVIDER="bogus")
    with pytest.raises(Exception):
        Settings(_env_file=None, FUSION_METHOD="bogus")


def test_openai_compatible_provider_requires_api_key():
    with pytest.raises(Exception):
        Settings(_env_file=None, LLM_PROVIDER="openai-compatible", LLM_API_KEY="")

    parsed = Settings(
        _env_file=None, LLM_PROVIDER="openai-compatible", LLM_API_KEY="sk-test"
    )
    assert parsed.llm_api_key.get_secret_value() == "sk-test"


def test_api_key_is_masked_in_repr_and_str():
    canary = "sk-canary-7f3d9e2b-secret"
    parsed = Settings(_env_file=None, LLM_API_KEY=canary)

    assert canary not in repr(parsed)
    assert canary not in str(parsed)


def test_provider_and_queue_timeouts_must_fit_qa_deadline():
    with pytest.raises(Exception):
        Settings(
            _env_file=None,
            LLM_REQUEST_TIMEOUT_SECONDS=200,
            QA_DEADLINE_SECONDS=120,
        )
    with pytest.raises(Exception):
        Settings(
            _env_file=None,
            QA_QUEUE_TIMEOUT_SECONDS=200,
            QA_DEADLINE_SECONDS=120,
        )
    # Exactly at the deadline is allowed.
    parsed = Settings(
        _env_file=None,
        LLM_REQUEST_TIMEOUT_SECONDS=120,
        QA_QUEUE_TIMEOUT_SECONDS=120,
        QA_DEADLINE_SECONDS=120,
    )
    assert parsed.qa_deadline_seconds == 120


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(Exception):
        Settings(_env_file=None, CHUNK_SIZE=500, CHUNK_OVERLAP=500)
    with pytest.raises(Exception):
        Settings(_env_file=None, CHUNK_SIZE=500, CHUNK_OVERLAP=600)
    with pytest.raises(Exception):
        Settings(_env_file=None, CHUNK_SIZE=0)
    parsed = Settings(_env_file=None, CHUNK_SIZE=500, CHUNK_OVERLAP=499)
    assert parsed.chunk_overlap == 499


def test_positive_limit_bounds():
    with pytest.raises(Exception):
        Settings(_env_file=None, UPLOAD_MAX_BYTES=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, MAX_DOCUMENT_PAGES=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, MAX_DOCUMENT_PAGES=101)  # above supported bound
    with pytest.raises(Exception):
        Settings(_env_file=None, DENSE_SEARCH_LIMIT=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, SPARSE_SEARCH_LIMIT=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, RERANKER_TOP_K=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, RERANKER_OUTPUT_K=0)
    with pytest.raises(Exception):
        # output selection cannot exceed the candidate pool
        Settings(_env_file=None, RERANKER_TOP_K=5, RERANKER_OUTPUT_K=10)
    with pytest.raises(Exception):
        Settings(_env_file=None, RETRY_MAX_ATTEMPTS=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, RETRY_MAX_ATTEMPTS=6)
    with pytest.raises(Exception):
        Settings(_env_file=None, RETRY_BASE_DELAY_SECONDS=0)
    with pytest.raises(Exception):
        Settings(_env_file=None, RETRY_MAX_DELAY_SECONDS=-1)
    with pytest.raises(Exception):
        Settings(_env_file=None, QA_MAX_CONCURRENT=0)


# === Config drift: Settings / .env.example / Compose stay in sync ===

# Keys consumed directly by libraries (fastembed reads FASTEMBED_CACHE_PATH
# from the environment), plus the deliberately preserved legacy
# eval-generation block in .env.example ("unused by current code; preserved")
# — the explicit, reviewed allowlist. Any OTHER unowned key fails the guard.
EXTRA_ENV_KEYS = {
    "FASTEMBED_CACHE_PATH",
    "EVAL_GENERATION_MODEL",
    "EVAL_GENERATION_BASE_URL",
    "EVAL_GENERATION_API_KEY",
    "EVAL_JUDGE_MODEL",
    "EVAL_JUDGE_BASE_URL",
    "EVAL_NUM_QUESTIONS",
}


def test_every_env_example_key_is_a_settings_alias_or_allowlisted():
    aliases = {
        field.alias or name.upper()
        for model in (Settings, EvalSettings)
        for name, field in model.model_fields.items()
    }
    unknown = example_keys() - aliases - EXTRA_ENV_KEYS
    assert unknown == set(), f".env.example keys with no owner: {unknown}"


def test_compose_publishes_ports_on_localhost_only():
    import re

    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # Matches "6379:6379" (binds 0.0.0.0 — must be flagged) and
    # "127.0.0.1:6379:6379" forms alike.
    published = re.findall(r'^\s+-\s+"([0-9.:]+:\d+)"\s*$', text, re.M)
    assert published, "expected published port mappings in docker-compose.yml"
    exposed = [p for p in published if not p.startswith("127.0.0.1:")]
    assert exposed == [], f"ports bound beyond localhost: {exposed}"


def test_compose_app_and_worker_share_one_image():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert text.count("build: .") == 2  # app + worker build the same image


def test_compose_ollama_provisions_the_configured_model():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert 'ollama pull "$LLM_MODEL"' in text
    assert "LLM_MODEL=${LLM_MODEL:-" in text


def test_compose_runs_non_root_friendly_cache_paths():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "/root/.cache" not in text  # runtime user is not root
