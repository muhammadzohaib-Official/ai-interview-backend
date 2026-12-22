"""Centralized environment-driven configuration for the AI Interview backend."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Service metadata
    app_name: str = "AI Adaptive Interview Backend"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Groq LLM configuration
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-20b", alias="GROQ_MODEL")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.5, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=2048, ge=256, le=8192, alias="LLM_MAX_TOKENS")
    llm_timeout_seconds: int = Field(default=60, ge=5, le=180, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, ge=0, le=5, alias="LLM_MAX_RETRIES")

    # PDF & Resume limits
    max_pdf_size_mb: int = Field(default=5, ge=1, le=25, alias="MAX_PDF_SIZE_MB")
    max_pdf_pages: int = Field(default=10, ge=1, le=50, alias="MAX_PDF_PAGES")
    max_resume_chars: int = Field(default=15000, ge=1000, le=50000, alias="MAX_RESUME_CHARS")
    tessdata_prefix: Optional[str] = Field(default=None, alias="TESSDATA_PREFIX")

    # Session management
    session_ttl_seconds: int = Field(default=3600, ge=60, le=86400, alias="SESSION_TTL_SECONDS")
    storage_backend: str = Field(default="in_memory", alias="STORAGE_BACKEND")

    # Final score weights (configurable; must sum to 1.0)
    weight_knowledge: float = Field(default=0.40, ge=0.0, le=1.0, alias="WEIGHT_KNOWLEDGE")
    weight_delivery: float = Field(default=0.25, ge=0.0, le=1.0, alias="WEIGHT_DELIVERY")
    weight_job_readiness: float = Field(default=0.35, ge=0.0, le=1.0, alias="WEIGHT_JOB_READINESS")

    # CORS configuration (comma-separated origins or "*")
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    @model_validator(mode="after")
    def validate_score_weights(self) -> "Settings":
        total = self.weight_knowledge + self.weight_delivery + self.weight_job_readiness
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"Final score weights must sum to 1.0 (got {total:.4f}: "
                f"knowledge={self.weight_knowledge}, delivery={self.weight_delivery}, "
                f"job_readiness={self.weight_job_readiness})."
            )
        return self

    @property
    def max_pdf_size_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
