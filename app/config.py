"""Application configuration.

All settings can be overridden via environment variables or a `.env` file.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Data-Analyst Pipeline"
    app_version: str = "0.1.0"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_temperature: float = 0.2
    llm_enabled: bool = True

    # Storage
    data_dir: Path = BASE_DIR / "data"

    # Limits
    max_upload_mb: int = 50
    max_rows: int = 200_000

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
