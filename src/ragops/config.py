"""Typed configuration loaded from environment variables (12-factor style)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="RAGOPS_", extra="ignore", populate_by_name=True
    )

    # Ordered list of LLM providers; the first healthy one wins, the rest are failovers.
    # Supported: "openai", "gemini", "fake" (deterministic, offline - used in tests/CI).
    llm_providers: list[str] = ["fake"]
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"

    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3
    llm_retry_base_delay_s: float = 0.5

    # ":memory:" runs Qdrant embedded in-process; set a URL (http://qdrant:6333) for a server.
    qdrant_location: str = ":memory:"
    qdrant_collection: str = "docs"
    embedding_dim: int = 256
    top_k: int = 3

    docs_dir: str = "data/docs"

    # OpenTelemetry: if unset, spans go to the console exporter only when otel_console=True.
    otel_service_name: str = "ragops"
    otel_exporter_otlp_endpoint: str | None = None
    otel_exporter_otlp_headers: str | None = None  # "Key=Value,Key2=Value2"
    otel_console: bool = False

    # Langfuse: also accepts the standard LANGFUSE_* names used by Langfuse's own SDKs.
    # If keys are set and no explicit OTLP endpoint is given, traces go to Langfuse.
    langfuse_public_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LANGFUSE_PUBLIC_KEY", "RAGOPS_LANGFUSE_PUBLIC_KEY"),
    )
    langfuse_secret_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("LANGFUSE_SECRET_KEY", "RAGOPS_LANGFUSE_SECRET_KEY"),
    )
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_BASE_URL", "LANGFUSE_HOST", "RAGOPS_LANGFUSE_HOST"),
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
