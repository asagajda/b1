"""Application configuration from environment variables."""

from pydantic_settings import BaseSettings
from pydantic import Field, SecretStr, field_validator, model_validator

# Minimum tokens that must remain for system prompt + question + at least one
# chunk after output and safety reservations; below this the configuration is
# impossible and must fail fast at startup.
MIN_CONTEXT_TOKENS = 1024

SUPPORTED_PROVIDERS = frozenset({"ollama", "openai-compatible"})
SUPPORTED_FUSIONS = frozenset({"rrf", "dbsf"})


class Settings(BaseSettings):
    # Infrastructure
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    celery_broker_url: str = Field(default="redis://localhost:6379/0", alias="CELERY_BROKER_URL")
    celery_result_backend: str = Field(default="redis://localhost:6379/1", alias="CELERY_RESULT_BACKEND")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(default="documents", alias="QDRANT_COLLECTION")

    # Embedding model (dense)
    embedding_model: str = Field(default="intfloat/multilingual-e5-base", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=768, alias="EMBEDDING_DIM")
    # Empty means unspecified/mutable tag; diagnostics must say so rather than
    # claim immutable pinning.
    embedding_revision: str = Field(default="", alias="EMBEDDING_REVISION")
    # Immutable reranker revision; empty = mutable tag (not reproducible).
    reranker_revision: str = Field(default="", alias="RERANKER_REVISION")

    # Sparse search (FastEmbed; Qdrant/bm25 is stateless — no vocab to fit)
    sparse_model: str = Field(default="Qdrant/bm25", alias="SPARSE_MODEL")
    sparse_language: str = Field(default="russian", alias="SPARSE_LANGUAGE")
    sparse_idf_modifier: bool = Field(default=True, alias="SPARSE_IDF_MODIFIER")
    bm25_k1: float = Field(default=1.5, alias="BM25_K1")  # used when sparse_model=Qdrant/bm25
    bm25_b: float = Field(default=0.75, alias="BM25_B")

    # Hybrid search
    dense_search_limit: int = Field(default=50, ge=1, alias="DENSE_SEARCH_LIMIT")
    sparse_search_limit: int = Field(default=50, ge=1, alias="SPARSE_SEARCH_LIMIT")
    fusion_method: str = Field(default="rrf", alias="FUSION_METHOD")

    # Reranker
    reranker_model: str = Field(default="BAAI/bge-reranker-v2-m3", alias="RERANKER_MODEL")
    reranker_top_k: int = Field(default=30, ge=1, alias="RERANKER_TOP_K")
    # 10 (not 5): the frozen eval showed gold evidence reaching fusion but
    # dropped by the reranker at 5 (reranked recall 0.947 -> 1.0 at 10, QA
    # outcomes unchanged, bounded latency cost) — see eval/README.md.
    reranker_output_k: int = Field(default=10, ge=1, alias="RERANKER_OUTPUT_K")

    # LLM
    llm_provider: str = Field(default="ollama", alias="LLM_PROVIDER")
    llm_model: str = Field(default="qwen2.5:7b", alias="LLM_MODEL")
    llm_base_url: str = Field(default="http://localhost:11434", alias="LLM_BASE_URL")
    # Secret: masked in repr/str; only required for openai-compatible provider.
    llm_api_key: SecretStr = Field(default=SecretStr(""), alias="LLM_API_KEY")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=2048, ge=1, alias="LLM_MAX_TOKENS")
    llm_num_ctx: int = Field(default=8192, ge=1, alias="LLM_NUM_CTX")
    # Per-attempt provider client timeout; must fit within the QA deadline.
    llm_request_timeout_seconds: float = Field(default=60, gt=0, alias="LLM_REQUEST_TIMEOUT_SECONDS")
    # Reserved on top of the output budget so estimation error can never
    # overflow the provider context window.
    context_safety_tokens: int = Field(default=256, ge=0, alias="CONTEXT_SAFETY_TOKENS")

    # QA admission control + outer generation deadline
    qa_max_concurrent: int = Field(default=1, ge=1, le=32, alias="QA_MAX_CONCURRENT")
    qa_queue_timeout_seconds: float = Field(default=30, ge=0, alias="QA_QUEUE_TIMEOUT_SECONDS")
    qa_deadline_seconds: float = Field(default=120, gt=0, alias="QA_DEADLINE_SECONDS")

    # Bounded semantic grounding: at most one repair attempt per answer, and
    # a separate output-token budget for verification/answerability calls.
    grounding_max_repairs: int = Field(default=1, ge=0, le=1, alias="GROUNDING_MAX_REPAIRS")
    verification_max_tokens: int = Field(default=1024, gt=0, alias="VERIFICATION_MAX_TOKENS")

    # Retry policy for transient dependency failures (bounded exponential jitter)
    retry_max_attempts: int = Field(default=3, ge=1, le=5, alias="RETRY_MAX_ATTEMPTS")
    retry_base_delay_seconds: float = Field(default=0.5, gt=0, alias="RETRY_BASE_DELAY_SECONDS")
    retry_max_delay_seconds: float = Field(default=4.0, gt=0, alias="RETRY_MAX_DELAY_SECONDS")

    # Startup recovery: a queued run whose broker submission is older than this
    # is presumed lost (broker flush/rollback) and is requeued as a new attempt
    # instead of waiting on a message that will never arrive.
    recovery_stale_queue_seconds: float = Field(
        default=300.0, gt=0, alias="RECOVERY_STALE_QUEUE_SECONDS"
    )

    # Chunking
    chunk_size: int = Field(default=1000, gt=0, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, ge=0, alias="CHUNK_OVERLAP")

    # DOCX normalization (LibreOffice headless, shared API/worker image)
    docx_convert_timeout_seconds: float = Field(default=120, gt=0, alias="DOCX_CONVERT_TIMEOUT_SECONDS")

    # OCR (local Tesseract, page-selective: only substantive no-text pages)
    ocr_enabled: bool = Field(default=True, alias="OCR_ENABLED")
    ocr_dpi: int = Field(default=300, ge=72, le=600, alias="OCR_DPI")
    ocr_languages: str = Field(default="rus+eng", min_length=1, alias="OCR_LANGUAGES")
    ocr_page_timeout_seconds: float = Field(default=30, gt=0, alias="OCR_PAGE_TIMEOUT_SECONDS")

    # Runtime
    device: str = Field(default="cpu", alias="DEVICE")
    upload_dir: str = Field(default="/app/uploads", alias="UPLOAD_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    upload_max_bytes: int = Field(default=104857600, gt=0, alias="UPLOAD_MAX_BYTES")  # 100 MiB
    max_document_pages: int = Field(default=100, ge=1, le=100, alias="MAX_DOCUMENT_PAGES")
    # Dependency deadlines (each individual operation, not the outer budget)
    qdrant_timeout_seconds: float = Field(default=5, alias="QDRANT_TIMEOUT_SECONDS")
    redis_socket_timeout_seconds: float = Field(default=2, alias="REDIS_SOCKET_TIMEOUT_SECONDS")
    redis_connect_timeout_seconds: float = Field(default=2, alias="REDIS_CONNECT_TIMEOUT_SECONDS")

    model_config = {"env_file": ".env", "extra": "ignore"}

    @field_validator("llm_provider")
    @classmethod
    def provider_is_supported(cls, value: str) -> str:
        if value not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER={value!r} is not supported; "
                f"choose one of {sorted(SUPPORTED_PROVIDERS)}"
            )
        return value

    @field_validator("fusion_method")
    @classmethod
    def fusion_is_supported(cls, value: str) -> str:
        if value.lower() not in SUPPORTED_FUSIONS:
            raise ValueError(
                f"FUSION_METHOD={value!r} is not supported; "
                f"choose one of {sorted(SUPPORTED_FUSIONS)}"
            )
        return value

    @model_validator(mode="after")
    def context_budget_is_viable(self) -> "Settings":
        budget = self.llm_num_ctx - self.llm_max_tokens - self.context_safety_tokens
        if budget < MIN_CONTEXT_TOKENS:
            raise ValueError(
                f"LLM_NUM_CTX={self.llm_num_ctx} minus LLM_MAX_TOKENS="
                f"{self.llm_max_tokens} and CONTEXT_SAFETY_TOKENS="
                f"{self.context_safety_tokens} leaves {budget} tokens for the "
                f"prompt; at least {MIN_CONTEXT_TOKENS} are required"
            )
        return self

    @model_validator(mode="after")
    def reliability_budgets_are_coherent(self) -> "Settings":
        """Cross-field fail-fast rules: no silent fallback, no impossible budgets."""
        if self.llm_provider == "openai-compatible" and not self.llm_api_key.get_secret_value():
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER=openai-compatible"
            )
        if self.llm_request_timeout_seconds > self.qa_deadline_seconds:
            raise ValueError(
                f"LLM_REQUEST_TIMEOUT_SECONDS={self.llm_request_timeout_seconds} "
                f"exceeds QA_DEADLINE_SECONDS={self.qa_deadline_seconds}; a single "
                "provider attempt must fit within the outer QA deadline"
            )
        if self.qa_queue_timeout_seconds > self.qa_deadline_seconds:
            raise ValueError(
                f"QA_QUEUE_TIMEOUT_SECONDS={self.qa_queue_timeout_seconds} "
                f"exceeds QA_DEADLINE_SECONDS={self.qa_deadline_seconds}"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP={self.chunk_overlap} must be smaller than "
                f"CHUNK_SIZE={self.chunk_size}"
            )
        if self.reranker_output_k > self.reranker_top_k:
            raise ValueError(
                f"RERANKER_OUTPUT_K={self.reranker_output_k} cannot exceed "
                f"RERANKER_TOP_K={self.reranker_top_k}"
            )
        return self


settings = Settings()
