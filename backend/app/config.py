"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve project root (.env lives at workspace root)
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Runtime configuration for The Data Janitor."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ai_provider: str = "groq"
    groq_api_key: str = ""
    ai_model: str = "openai/gpt-oss-120b"
    ai_base_url: str = "https://api.groq.com/openai/v1"
    ai_api_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    ai_timeout_seconds: int = 45

    max_file_size_mb: int = 100
    max_upload_mb: Optional[int] = None
    max_rows: int = 500_000
    storage_dir: str = str(PROJECT_ROOT / "storage")
    database_path: str = str(PROJECT_ROOT / "storage" / "janitor.db")
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    api_access_token: Optional[str] = None
    session_retention_hours: int = 72

    @model_validator(mode="after")
    def _sync_upload_limits(self) -> "Settings":
        if self.max_upload_mb is not None:
            self.max_file_size_mb = int(self.max_upload_mb)
        else:
            self.max_upload_mb = int(self.max_file_size_mb)
        return self

    @property
    def resolved_storage_dir(self) -> Path:
        p = Path(self.storage_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_database_path(self) -> Path:
        p = Path(self.database_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def provider_configs(self) -> List[Dict[str, str]]:
        """Ordered list of configured OpenAI-compatible free-tier LLM endpoints for failover."""
        preferred = (self.ai_provider or "groq").strip().lower()
        groq_key = (self.groq_api_key or (self.ai_api_key if preferred == "groq" else "")).strip()
        gemini_key = (self.gemini_api_key or (self.ai_api_key if preferred == "gemini" else "")).strip()
        openrouter_key = (self.openrouter_api_key or (self.ai_api_key if preferred == "openrouter" else "")).strip()

        candidates: Dict[str, Dict[str, str]] = {}
        if groq_key:
            candidates["groq"] = {
                "provider": "groq",
                "api_key": groq_key,
                "base_url": (self.ai_base_url if preferred == "groq" and self.ai_base_url else "https://api.groq.com/openai/v1").strip().rstrip("/"),
                "model": (self.ai_model or "openai/gpt-oss-120b").strip(),
            }
        if gemini_key:
            candidates["gemini"] = {
                "provider": "gemini",
                "api_key": gemini_key,
                "base_url": (self.gemini_base_url or "https://generativelanguage.googleapis.com/v1beta/openai").strip().rstrip("/"),
                "model": (self.ai_model if preferred == "gemini" and self.ai_model else self.gemini_model).strip(),
            }
        if openrouter_key:
            candidates["openrouter"] = {
                "provider": "openrouter",
                "api_key": openrouter_key,
                "base_url": (self.openrouter_base_url or "https://openrouter.ai/api/v1").strip().rstrip("/"),
                "model": (self.ai_model if preferred == "openrouter" and self.ai_model else self.openrouter_model).strip(),
            }
        if preferred not in {"groq", "gemini", "openrouter", "fallback", ""} and (self.ai_api_key or groq_key):
            candidates[preferred] = {
                "provider": preferred,
                "api_key": (self.ai_api_key or groq_key).strip(),
                "base_url": (self.ai_base_url or "").strip().rstrip("/"),
                "model": (self.ai_model or "").strip(),
            }

        ordered: List[Dict[str, str]] = []
        order = [preferred, "groq", "gemini", "openrouter"]
        seen: set = set()
        for name in order:
            if name in candidates and name not in seen and candidates[name].get("base_url"):
                ordered.append(candidates[name])
                seen.add(name)
        return ordered

    @property
    def effective_api_key(self) -> str:
        cfgs = self.provider_configs()
        if cfgs:
            return cfgs[0]["api_key"]
        return (self.ai_api_key or self.groq_api_key or self.gemini_api_key or self.openrouter_api_key or "").strip()

    @property
    def effective_base_url(self) -> str:
        cfgs = self.provider_configs()
        if cfgs:
            return cfgs[0]["base_url"]
        base = (self.ai_base_url or "").strip().rstrip("/")
        if not base and self.ai_provider.lower() == "groq":
            return "https://api.groq.com/openai/v1"
        return base

    @property
    def is_ai_configured(self) -> bool:
        return bool(self.provider_configs())

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
