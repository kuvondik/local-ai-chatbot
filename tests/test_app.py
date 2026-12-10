"""End-to-end tests of the Streamlit app, with Ollama replaced by fakes."""

from __future__ import annotations

from pathlib import Path

import httpx
import ollama
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from streamlit.testing.v1 import AppTest

from chat_store import ChatStore
from tests.conftest import FakeChatOllama, FakeOllamaServer

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

pytestmark = pytest.mark.usefixtures("app_env")


@pytest.fixture
def app(ollama_server: FakeOllamaServer, fake_llm: type[FakeChatOllama]) -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


def send(app: AppTest, text: str) -> AppTest:
    app.chat_input[0].set_value(text).run()
    assert not app.exception, app.exception
    return app


def chat_texts(app: AppTest) -> list[tuple[str, str]]:
    """(role, text) of every message bubble in the main area."""
    return [
        (msg.name, " ".join(md.value for md in msg.markdown).strip())
        for msg in app.main.chat_message
    ]


# --------------------------------------------------------------------------- #
# First load
# --------------------------------------------------------------------------- #
def test_first_load_shows_welcome_and_empty_history(app: AppTest) -> None:
    assert not app.exception
    assert app.session_state.messages == []
    assert "Hi! I'm your local chatbot" in chat_texts(app)[0][1]
    assert "Your chats will appear here." in [c.value for c in app.sidebar.caption]


def test_page_uses_title_from_settings(app: AppTest) -> None:
    assert any("Test Chatbot" in md.value for md in app.main.markdown)


def test_model_picker_lists_ollama_models(
    app: AppTest, ollama_server: FakeOllamaServer
) -> None:
    picker = app.selectbox(key="model")
    assert picker.options == ["default-model", "other-model"]
    assert picker.value == "default-model"
    assert ollama_server.requested_urls == ["http://ollama.test:11434/api/tags"]


def test_first_installed_model_is_used_when_default_is_missing(
    ollama_server: FakeOllamaServer, fake_llm: type[FakeChatOllama]
) -> None:
    ollama_server.models = ["llama3:8b", "qwen3:4b"]
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert app.selectbox(key="model").value == "llama3:8b"


def test_unreachable_ollama_falls_back_to_default_model(
    ollama_server: FakeOllamaServer, fake_llm: type[FakeChatOllama]
) -> None:
    ollama_server.reachable = False
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception
    assert app.selectbox(key="model").options == ["default-model"]


# --------------------------------------------------------------------------- #
# Chatting
# --------------------------------------------------------------------------- #
def test_reply_is_streamed_and_chat_saved(
    app: AppTest, fake_llm: type[FakeChatOllama], chats_dir: Path
) -> None:
    send(app, "What is the capital of France?")

    assert chat_texts(app) == [
        ("user", "What is the capital of France?"),
        ("assistant", "Hello from the fake model!"),
    ]
    [chat] = ChatStore(chats_dir).list()
    assert chat.id == app.session_state.chat_id
    assert chat.title == "What is the capital of France?"
    assert chat.model == "default-model"
    assert [m["role"] for m in chat.messages] == ["user", "assistant"]
    assert chat.messages[1]["content"].strip() == "Hello from the fake model!"


def test_new_chat_appears_in_sidebar(app: AppTest) -> None:
    send(app, "Plan a trip")
    chat_id = app.session_state.chat_id
    assert app.sidebar.button(key=f"open_{chat_id}").label == "Plan a trip"
    assert "Today" in [c.value for c in app.sidebar.caption]


def test_model_receives_system_prompt_and_history(
    app: AppTest, fake_llm: type[FakeChatOllama]
) -> None:
    send(app, "first")
    send(app, "second")

    llm = fake_llm.instances[-1]
    assert llm.kwargs["model"] == "default-model"
    assert llm.kwargs["base_url"] == "http://ollama.test:11434"
    assert llm.kwargs["temperature"] == 0.7
    assert llm.kwargs["num_ctx"] == 4096
    assert llm.kwargs["reasoning"] is False
    assert [type(m) for m in llm.received] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        HumanMessage,
    ]
    assert llm.received[0].content == "Default system prompt."
    assert llm.received[-1].content == "second"


def test_history_sent_to_model_is_limited(
    monkeypatch: pytest.MonkeyPatch,
    ollama_server: FakeOllamaServer,
    fake_llm: type[FakeChatOllama],
) -> None:
    monkeypatch.setenv("CHATBOT_MAX_HISTORY_MESSAGES", "3")
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    for text in ["one", "two", "three"]:
        send(app, text)

    received = fake_llm.instances[-1].received
    assert isinstance(received[0], SystemMessage)
    assert [m.content.strip() for m in received[1:]] == [
        "two",
        "Hello from the fake model!",
        "three",
    ]


def test_selected_model_and_settings_are_used(
    app: AppTest, fake_llm: type[FakeChatOllama]
) -> None:
    app.selectbox(key="model").set_value("other-model")
    app.session_state["temperature"] = 0.2
    app.session_state["system_prompt"] = "   "  # blank: default prompt is used
    send(app, "hi")

    llm = fake_llm.instances[-1]
    assert llm.kwargs["model"] == "other-model"
    assert llm.kwargs["temperature"] == 0.2
    assert llm.received[0].content == "Default system prompt."


@pytest.mark.parametrize(
    "error",
    [
        ollama.ResponseError("model 'x' not found", status_code=404),
        httpx.ConnectError("Connection refused"),
        ConnectionError("Connection refused"),
    ],
    ids=["model-not-found", "server-down", "connection-error"],
)
def test_model_errors_are_shown_and_not_saved_as_replies(
    app: AppTest, fake_llm: type[FakeChatOllama], chats_dir: Path, error: Exception
) -> None:
    send(app, "hello")  # an existing chat, so the page isn't redrawn after the error
    fake_llm.error = error
    send(app, "are you there?")

    [shown] = app.error
    assert "Couldn't reach the model" in shown.value
    assert "default-model" in shown.value
    [chat] = ChatStore(chats_dir).list()
    assert [m["role"] for m in chat.messages] == ["user", "assistant", "user"]


def test_bugs_in_the_model_call_are_not_hidden(
    app: AppTest, fake_llm: type[FakeChatOllama]
) -> None:
    fake_llm.error = KeyError("unexpected")
    app.chat_input[0].set_value("hi").run()
    assert app.exception
    assert not app.error


def test_empty_reply_is_not_saved(
    app: AppTest, fake_llm: type[FakeChatOllama], chats_dir: Path
) -> None:
    fake_llm.reply = ""
    send(app, "say nothing")
    [chat] = ChatStore(chats_dir).list()
    assert [m["role"] for m in chat.messages] == ["user"]


# --------------------------------------------------------------------------- #
# Chat history
# --------------------------------------------------------------------------- #
@pytest.fixture
def saved_chat_id(chats_dir: Path) -> str:
    store = ChatStore(chats_dir)
    chat = store.create(title="Saved chat", model="other-model")
    chat.messages = [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
    ]
    store.save(chat)
    return chat.id


def test_saved_chat_can_be_opened(app_with_saved: AppTest, saved_chat_id: str) -> None:
    app_with_saved.sidebar.button(key=f"open_{saved_chat_id}").click().run()

    assert app_with_saved.session_state.chat_id == saved_chat_id
    assert chat_texts(app_with_saved) == [
        ("user", "old question"),
        ("assistant", "old answer"),
    ]
    assert app_with_saved.selectbox(key="model").value == "other-model"


def test_opened_chat_continues_in_same_file(
    app_with_saved: AppTest,
    saved_chat_id: str,
    fake_llm: type[FakeChatOllama],
    chats_dir: Path,
) -> None:
    app_with_saved.sidebar.button(key=f"open_{saved_chat_id}").click().run()
    send(app_with_saved, "follow-up")

    [chat] = ChatStore(chats_dir).list()
    assert chat.id == saved_chat_id
    assert [m["content"] for m in chat.messages][:3] == [
        "old question",
        "old answer",
        "follow-up",
    ]
    assert [type(m) for m in fake_llm.instances[-1].received][1:3] == [
        HumanMessage,
        AIMessage,
    ]


def test_new_chat_button_clears_conversation(
    app_with_saved: AppTest, saved_chat_id: str
) -> None:
    app_with_saved.sidebar.button(key=f"open_{saved_chat_id}").click().run()
    app_with_saved.sidebar.button(key="sidebar_new_chat").click().run()

    assert app_with_saved.session_state.chat_id is None
    assert app_with_saved.session_state.messages == []


def test_chat_can_be_renamed(
    app_with_saved: AppTest, saved_chat_id: str, chats_dir: Path
) -> None:
    app_with_saved.text_input(key=f"rename_{saved_chat_id}").set_value("  New   name ")
    app_with_saved.button(key=f"do_rename_{saved_chat_id}").click().run()

    assert ChatStore(chats_dir).get(saved_chat_id).title == "New name"
    assert (
        app_with_saved.sidebar.button(key=f"open_{saved_chat_id}").label == "New name"
    )


def test_open_chat_can_be_deleted(
    app_with_saved: AppTest, saved_chat_id: str, chats_dir: Path
) -> None:
    app_with_saved.sidebar.button(key=f"open_{saved_chat_id}").click().run()
    app_with_saved.button(key=f"delete_{saved_chat_id}").click().run()

    assert ChatStore(chats_dir).list() == []
    assert app_with_saved.session_state.chat_id is None
    assert app_with_saved.session_state.messages == []
    assert "Your chats will appear here." in [
        c.value for c in app_with_saved.sidebar.caption
    ]


@pytest.fixture
def app_with_saved(
    saved_chat_id: str,
    ollama_server: FakeOllamaServer,
    fake_llm: type[FakeChatOllama],
) -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()
