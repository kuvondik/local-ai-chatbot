"""Shared fixtures: settings from the environment and fake Ollama services."""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import langchain_ollama
import pytest
import streamlit as st
from langchain_core.messages import AIMessageChunk, BaseMessage

# Values for every required setting, so tests never depend on a local .env.
REQUIRED_SETTINGS = {
    "OLLAMA_TIMEOUT_SECONDS": "1",
    "MODELS_CACHE_TTL_SECONDS": "0",
    "REASONING": "false",
    "DEFAULT_MODEL": "default-model",
    "DEFAULT_SYSTEM_PROMPT": "Default system prompt.",
    "DEFAULT_TEMPERATURE": "0.7",
    "DEFAULT_NUM_CTX": "4096",
    "MAX_HISTORY_MESSAGES": "20",
    "APP_TITLE": "Test Chatbot",
    "APP_ICON": "🤖",
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the developer's own Ollama/chatbot variables from the environment."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    for name in list(os.environ):
        if name.startswith("CHATBOT_"):
            monkeypatch.delenv(name)


@pytest.fixture
def chats_dir(tmp_path: Path) -> Path:
    return tmp_path / "chats"


@pytest.fixture
def app_env(monkeypatch: pytest.MonkeyPatch, chats_dir: Path) -> None:
    """Configure the app through the environment (it overrides .env)."""
    for name, value in REQUIRED_SETTINGS.items():
        monkeypatch.setenv(f"CHATBOT_{name}", value)
    monkeypatch.setenv("CHATBOT_OLLAMA_URL", "http://ollama.test:11434")
    monkeypatch.setenv("CHATBOT_CHATS_DIR", str(chats_dir))


class FakeOllamaServer:
    """Stands in for ``urllib.request.urlopen`` against Ollama's /api/tags."""

    def __init__(self) -> None:
        self.models: list[str] = ["default-model", "other-model"]
        self.reachable = True
        self.requested_urls: list[str] = []

    def urlopen(self, url: str, timeout: float | None = None) -> io.BytesIO:
        self.requested_urls.append(url)
        if not self.reachable:
            raise urllib.error.URLError("connection refused")
        payload = {"models": [{"name": name} for name in self.models]}
        return io.BytesIO(json.dumps(payload).encode())


class FakeChatOllama:
    """Stands in for ``langchain_ollama.ChatOllama``; streams a canned reply."""

    reply = "Hello from the fake model!"
    error: Exception | None = None
    instances: ClassVar[list[FakeChatOllama]] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.received: list[BaseMessage] = []
        type(self).instances.append(self)

    def stream(self, messages: list[BaseMessage]) -> Iterator[AIMessageChunk]:
        self.received = messages
        if self.error is not None:
            raise self.error
        for word in self.reply.split(" "):
            yield AIMessageChunk(content=word + " ")


@pytest.fixture
def ollama_server(monkeypatch: pytest.MonkeyPatch) -> FakeOllamaServer:
    server = FakeOllamaServer()
    monkeypatch.setattr(urllib.request, "urlopen", server.urlopen)
    return server


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> type[FakeChatOllama]:
    # A fresh subclass per test, so replies, errors and instances don't leak.
    fake = type("FakeChatOllama", (FakeChatOllama,), {"instances": []})
    monkeypatch.setattr(langchain_ollama, "ChatOllama", fake)
    return fake


@pytest.fixture(autouse=True)
def clear_streamlit_cache() -> Iterator[None]:
    """The model list is cached with st.cache_data; start each test fresh."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()
