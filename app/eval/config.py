"""Evaluation configuration: frozen-dataset runner settings."""

from pydantic_settings import BaseSettings
from pydantic import Field


class EvalSettings(BaseSettings):
    # Public API of the (disposable) eval stack; see eval/README.md.
    eval_api_url: str = Field(default="http://localhost:8001", alias="EVAL_API_URL")
    eval_qdrant_url: str = Field(default="http://localhost:6333", alias="EVAL_QDRANT_URL")
    eval_qdrant_collection: str = Field(
        default="eval_documents", alias="EVAL_QDRANT_COLLECTION"
    )
    # Job-store records for canonical-source verification (eval stack DB).
    eval_redis_url: str = Field(default="redis://localhost:6379/2", alias="EVAL_REDIS_URL")
    eval_output_dir: str = Field(default="eval_output", alias="EVAL_OUTPUT_DIR")
    eval_request_timeout_seconds: float = Field(
        default=180, gt=0, alias="EVAL_REQUEST_TIMEOUT_SECONDS"
    )

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = EvalSettings()
