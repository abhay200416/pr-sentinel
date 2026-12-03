from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=(_ROOT_ENV, ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    name: str = "pr sentinel"
    version: str = "0.1"

    # LLM providers
    google_api_key: str = ""
    groq_api_key: str = ""

    # Models
    google_model: str = ""
    groq_model: str = ""

    # Checkpointer
    checkpointer_db: str = ""

    # Observability
    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_base_url: str = ""

    # Git
    github_token: str = ""
    GITHUB_WEBHOOK_SECRET: str = ""
    ALLOWED_GITHUB_ACCOUNTS: str = "abhay200416"


settings = Settings()
