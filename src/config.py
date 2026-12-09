"""App configuration, read from environment variables and the ``.env`` file.

Each setting comes from a ``CHATBOT_``-prefixed variable (e.g.
``CHATBOT_DEFAULT_MODEL``). Real environment variables take precedence over
values in ``.env``. Copy ``.env.example`` to ``.env`` to get started; only
``CHATBOT_OLLAMA_URL`` and ``CHATBOT_CHATS_DIR`` are optional.
"""

import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SRC_DIR = Path(__file__).resolve().parent  # code, templates/, styles/
ROOT_DIR = SRC_DIR.parent  # project root: .env, outputs/
OUTPUT_DIR = ROOT_DIR / "outputs"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_OLLAMA_URL = f"http://localhost:{DEFAULT_OLLAMA_PORT}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CHATBOT_",
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Fields without a default must be set in .env (or the environment).

    # Ollama server. Optional: $OLLAMA_HOST if set, else the local default.
    ollama_url: str = Field(default=None, validate_default=True)
    ollama_timeout_seconds: float = Field(gt=0)
    models_cache_ttl_seconds: int = Field(ge=0)
    reasoning: bool

    # Defaults for the sidebar controls (bounds match the sliders).
    default_model: str
    default_system_prompt: str
    default_temperature: float = Field(ge=0.0, le=1.0)
    default_num_ctx: int = Field(ge=512, le=8192)

    # How many recent messages (user + assistant) are sent to the model.
    max_history_messages: int = Field(ge=1)

    # Folder where conversations are saved. Optional (relative paths: inside outputs/).
    chats_dir: Path = OUTPUT_DIR / "chats"

    # Page
    app_title: str
    app_icon: str

    @field_validator("chats_dir")
    @classmethod
    def _resolve_chats_dir(cls, value: Path) -> Path:
        path = value.expanduser()
        return path if path.is_absolute() else OUTPUT_DIR / path

    @field_validator("ollama_url", mode="before")
    @classmethod
    def _resolve_ollama_url(cls, value: object) -> str:
        url = str(value or "") or os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA_URL
        url = url.strip().rstrip("/")
        if "://" not in url:
            parts = urlsplit(f"http://{url}")
            if parts.port is None:
                parts = parts._replace(netloc=f"{parts.netloc}:{DEFAULT_OLLAMA_PORT}")
            url = urlunsplit(parts)
        return url
