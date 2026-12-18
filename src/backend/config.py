from functools import lru_cache
import json
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str | None = None
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "chatbot"
    postgres_password: str = "chatbot"
    postgres_db: str = "chatbot"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "company_documents"
    cohere_api_key: str = ""
    cohere_embed_model: str = "embed-english-v3.0"
    cohere_chat_model: str = "command-a-03-2025"
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 25
    chunk_size: int = 900
    chunk_overlap: int = 150
    cache_size: int = 100
    top_k: int = 6
    context_window_tokens: int = 100_000

    @property
    def effective_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return URL.create(
            "postgresql+asyncpg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

CONTEXT_CONFIG_PATH = Path(settings.upload_dir).parent / "context_config.json"


def get_context_window_tokens() -> int:
    try:
        value = json.loads(CONTEXT_CONFIG_PATH.read_text(encoding="utf-8")).get("context_window_tokens")
        if isinstance(value, int) and 10 <= value <= 100_000:
            return value
    except (OSError, ValueError, AttributeError):
        pass
    return max(10, min(100_000, settings.context_window_tokens))


def set_context_window_tokens(value: int) -> int:
    value = max(10, min(100_000, int(value)))
    CONTEXT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        config = json.loads(CONTEXT_CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            config = {}
    except (OSError, ValueError):
        config = {}
    config["context_window_tokens"] = value
    CONTEXT_CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return value


def get_custom_behavior() -> str:
    try:
        value = json.loads(CONTEXT_CONFIG_PATH.read_text(encoding="utf-8")).get("custom_behavior", "")
        return value[:2_000] if isinstance(value, str) else ""
    except (OSError, ValueError, AttributeError):
        return ""


def set_custom_behavior(value: str) -> str:
    value = value[:2_000].strip()
    try:
        config = json.loads(CONTEXT_CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            config = {}
    except (OSError, ValueError):
        config = {}
    config["custom_behavior"] = value
    CONTEXT_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTEXT_CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return value
