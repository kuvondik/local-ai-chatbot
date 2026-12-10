from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from config import DEFAULT_OLLAMA_URL, OUTPUT_DIR, Settings
from tests.conftest import REQUIRED_SETTINGS


def make_settings(**overrides: object) -> Settings:
    """Settings built from explicit values only, ignoring any .env file."""
    values: dict[str, object] = {k.lower(): v for k, v in REQUIRED_SETTINGS.items()}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_required_settings_are_parsed() -> None:
    settings = make_settings()
    assert settings.ollama_timeout_seconds == 1.0
    assert settings.reasoning is False
    assert settings.default_num_ctx == 4096


def test_missing_required_setting_is_an_error() -> None:
    values = {k.lower(): v for k, v in REQUIRED_SETTINGS.items()}
    del values["default_model"]
    with pytest.raises(ValidationError, match="default_model"):
        Settings(_env_file=None, **values)


def test_settings_are_read_from_prefixed_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in REQUIRED_SETTINGS.items():
        monkeypatch.setenv(f"CHATBOT_{name}", value)
    monkeypatch.setenv("CHATBOT_DEFAULT_MODEL", "from-env")
    assert Settings(_env_file=None).default_model == "from-env"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("default_temperature", 1.5),
        ("default_temperature", -0.1),
        ("default_num_ctx", 256),
        ("default_num_ctx", 16384),
        ("max_history_messages", 0),
        ("ollama_timeout_seconds", 0),
        ("models_cache_ttl_seconds", -1),
    ],
)
def test_out_of_range_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError, match=field):
        make_settings(**{field: value})


# --------------------------------------------------------------------------- #
# chats_dir
# --------------------------------------------------------------------------- #
def test_chats_dir_defaults_to_outputs_chats() -> None:
    assert make_settings().chats_dir == OUTPUT_DIR / "chats"


def test_relative_chats_dir_goes_inside_outputs() -> None:
    assert make_settings(chats_dir="archive").chats_dir == OUTPUT_DIR / "archive"


def test_absolute_chats_dir_is_kept(tmp_path: Path) -> None:
    assert make_settings(chats_dir=tmp_path).chats_dir == tmp_path


def test_home_in_chats_dir_is_expanded() -> None:
    assert make_settings(chats_dir="~/my-chats").chats_dir == Path.home() / "my-chats"


# --------------------------------------------------------------------------- #
# ollama_url
# --------------------------------------------------------------------------- #
def test_ollama_url_defaults_to_localhost() -> None:
    assert make_settings().ollama_url == DEFAULT_OLLAMA_URL


def test_ollama_url_falls_back_to_ollama_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434")
    assert make_settings().ollama_url == "http://gpu-box:11434"


def test_explicit_ollama_url_wins_over_ollama_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434")
    settings = make_settings(ollama_url="http://other:9999")
    assert settings.ollama_url == "http://other:9999"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://example.com:8080/", "http://example.com:8080"),
        ("  https://example.com  ", "https://example.com"),
        ("example.com", "http://example.com:11434"),
        ("example.com:8080", "http://example.com:8080"),
        ("0.0.0.0", "http://0.0.0.0:11434"),
        ("", DEFAULT_OLLAMA_URL),
    ],
)
def test_ollama_url_is_normalised(value: str, expected: str) -> None:
    assert make_settings(ollama_url=value).ollama_url == expected
