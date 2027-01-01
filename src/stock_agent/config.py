"""Application configuration and runtime settings management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root() -> Path:
    """Resolve the repository root directory."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = find_project_root()


class Settings(BaseSettings):
    """Environment-backed settings with optional runtime override file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.openai.com/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="gpt-4.1", alias="LLM_MODEL")

    llm_model_stage_1a: str = Field(default="", alias="LLM_MODEL_STAGE_1A")
    llm_model_stage_1b: str = Field(default="", alias="LLM_MODEL_STAGE_1B")
    llm_model_stage_1c: str = Field(default="", alias="LLM_MODEL_STAGE_1C")
    llm_model_stage_1d: str = Field(default="", alias="LLM_MODEL_STAGE_1D")
    llm_model_stage_2: str = Field(default="", alias="LLM_MODEL_STAGE_2")
    llm_model_stage_3: str = Field(default="", alias="LLM_MODEL_STAGE_3")
    llm_model_stage_3b: str = Field(default="", alias="LLM_MODEL_STAGE_3B")
    llm_model_stage_4: str = Field(default="", alias="LLM_MODEL_STAGE_4")

    sec_user_agent: str = Field(
        default="StockAgentResearch/0.1 contact@example.com",
        alias="SEC_USER_AGENT",
    )
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    fred_api_key: str = Field(default="", alias="FRED_API_KEY")
    data_ttl_days: int = Field(default=7, alias="DATA_TTL_DAYS")

    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def prompts_dir(self) -> Path:
        return PROJECT_ROOT / "prompts"

    @property
    def runs_dir(self) -> Path:
        path = PROJECT_ROOT / "runs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cache_dir(self) -> Path:
        path = PROJECT_ROOT / ".cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def library_dir(self) -> Path:
        base = self.runs_dir.parent if self.runs_dir != PROJECT_ROOT / "runs" else PROJECT_ROOT
        path = base / "library"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def runtime_settings_file(self) -> Path:
        return self.cache_dir / "runtime_settings.json"

    def model_for_stage(self, stage_id: str) -> str:
        mapping = {
            "1a": self.llm_model_stage_1a,
            "1b": self.llm_model_stage_1b,
            "1c": self.llm_model_stage_1c,
            "1d": self.llm_model_stage_1d,
            "2": self.llm_model_stage_2,
            "3": self.llm_model_stage_3,
            "3b": self.llm_model_stage_3b,
            "4": self.llm_model_stage_4,
        }
        override = mapping.get(stage_id, "").strip()
        return override or self.llm_model

    def apply_runtime_overrides(self) -> "Settings":
        """Overlay settings saved via the Web UI without mutating source files."""
        if self.runtime_settings_file.exists():
            try:
                data = json.loads(self.runtime_settings_file.read_text(encoding="utf-8"))
                for key, value in data.items():
                    if not hasattr(self, key):
                        continue
                    if key == "data_ttl_days":
                        try:
                            setattr(self, key, max(1, min(90, int(value))))
                        except (TypeError, ValueError):
                            pass
                    elif isinstance(value, str):
                        setattr(self, key, value)
            except Exception:
                pass
        return self

    def save_runtime_overrides(self, updates: dict[str, Any]) -> None:
        allowed = {
            "llm_api_key",
            "llm_base_url",
            "llm_model",
            "llm_model_stage_1a",
            "llm_model_stage_1b",
            "llm_model_stage_1c",
            "llm_model_stage_1d",
            "llm_model_stage_2",
            "llm_model_stage_3",
            "llm_model_stage_3b",
            "llm_model_stage_4",
            "sec_user_agent",
            "tavily_api_key",
            "fred_api_key",
            "data_ttl_days",
        }
        existing: dict[str, Any] = {}
        if self.runtime_settings_file.exists():
            try:
                existing = json.loads(self.runtime_settings_file.read_text(encoding="utf-8"))
            except Exception:
                existing = {}

        for key, value in updates.items():
            if key in allowed and value is not None:
                if key == "data_ttl_days":
                    try:
                        days = max(1, min(90, int(value)))
                        existing[key] = days
                        setattr(self, key, days)
                    except (TypeError, ValueError):
                        pass
                    continue
                val_str = str(value).strip()
                # Preserve existing secret if UI submits masked placeholder
                if key.endswith("_key") and val_str.startswith("***"):
                    continue
                existing[key] = val_str
                setattr(self, key, val_str)

        self.runtime_settings_file.write_text(
            json.dumps(existing, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def public_dict(self) -> dict[str, Any]:
        """Serialize settings safely for Web UI (masking API keys)."""
        def _mask(secret: str) -> str:
            if not secret:
                return ""
            if len(secret) <= 8:
                return "***"
            return f"***{secret[-4:]}"

        return {
            "llm_api_key_configured": bool(self.llm_api_key),
            "llm_api_key_masked": _mask(self.llm_api_key),
            "llm_base_url": self.llm_base_url,
            "llm_model": self.llm_model,
            "llm_model_stage_1a": self.llm_model_stage_1a,
            "llm_model_stage_1b": self.llm_model_stage_1b,
            "llm_model_stage_1c": self.llm_model_stage_1c,
            "llm_model_stage_1d": self.llm_model_stage_1d,
            "llm_model_stage_2": self.llm_model_stage_2,
            "llm_model_stage_3": self.llm_model_stage_3,
            "llm_model_stage_3b": self.llm_model_stage_3b,
            "llm_model_stage_4": self.llm_model_stage_4,
            "sec_user_agent": self.sec_user_agent,
            "tavily_api_key_configured": bool(self.tavily_api_key),
            "tavily_api_key_masked": _mask(self.tavily_api_key),
            "fred_api_key_configured": bool(self.fred_api_key),
            "data_ttl_days": int(self.data_ttl_days),
        }


def load_settings() -> Settings:
    return Settings().apply_runtime_overrides()
