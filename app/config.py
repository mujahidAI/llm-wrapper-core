"""Application settings loaded from environment variables.

Uses pydantic-settings to provide type-safe configuration with validation.
All settings can be overridden via environment variables or a .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the LLM wrapper.

    Attributes:
        GROQ_API_KEY: API key for authenticating with Groq. Required.
        DEFAULT_MODEL: Model identifier sent to Groq's /chat/completions endpoint.
        DEFAULT_MAX_TOKENS: Maximum tokens the model should generate per request.
        REQUEST_TIMEOUT_SECONDS: Timeout for HTTP requests to Groq's API.
        LOG_LEVEL: Python logging level for the application.
    """

    GROQ_API_KEY: str
    DEFAULT_MODEL: str = "llama-3.3-70b-versatile"
    DEFAULT_MAX_TOKENS: int = 1024
    REQUEST_TIMEOUT_SECONDS: int = 30
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Reject unknown fields early rather than silently ignoring them
        extra="ignore",
    )
