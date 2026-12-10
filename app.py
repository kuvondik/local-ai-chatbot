""" AI Chatbot with LangChain powered by local Ollama models."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable, Iterator
from string import Template

import httpx
import ollama
import streamlit as st
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    BaseMessageChunk,
    HumanMessage,
    SystemMessage,
)
from langchain_ollama import ChatOllama
from streamlit.delta_generator import DeltaGenerator

from chat_store import (
    ChatMessage,
    ChatStore,
    group_by_date,
    make_title,
    now_iso,
)
from config import ROOT_DIR, Settings

settings = Settings()
store = ChatStore(settings.chats_dir)

TEMPLATES_DIR = ROOT_DIR / "templates"
STYLES_DIR = ROOT_DIR / "styles"
STYLESHEETS = ("layout.css", "chat.css", "header.css", "history.css")


# --------------------------------------------------------------------------- #
# File helpers
# --------------------------------------------------------------------------- #
def render_template(name: str, **values: object) -> str:
    """Load ``templates/<name>`` and fill in its ``$placeholders``."""
    text = (TEMPLATES_DIR / name).read_text(encoding="utf-8").strip()
    return Template(text).safe_substitute(values)


def load_styles() -> None:
    """Inject the app's stylesheets from ``STYLES_DIR`` into the page."""
    css = "\n".join(
        (STYLES_DIR / name).read_text(encoding="utf-8") for name in STYLESHEETS
    )
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Ollama / LangChain helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, ttl=settings.models_cache_ttl_seconds)
def list_available_models(ollama_url: str, timeout: float, fallback: str) -> list[str]:
    """Return the models exposed by the Ollama server at ``ollama_url``.

    Falls back to ``[fallback]`` if Ollama is unreachable or returns something
    unexpected, so the UI still loads gracefully. The arguments are part of the
    cache key, so changing them in ``.env`` takes effect immediately.
    """
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=timeout) as resp:
            payload = json.loads(resp.read())
        models = [m["name"] for m in payload.get("models", [])]
    # Unreachable server (OSError), bad JSON (ValueError) or an unexpected
    # payload shape: fall back to the default instead of failing the page.
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return [fallback]
    return models or [fallback]


def build_llm(model: str, temperature: float, num_ctx: int) -> ChatOllama:
    """Create a configured ChatOllama instance for a single turn."""
    return ChatOllama(
        model=model,
        base_url=settings.ollama_url,
        temperature=temperature,
        num_ctx=num_ctx,
        reasoning=settings.reasoning,
    )


def to_langchain_messages(
    history: Iterable[ChatMessage], system_prompt: str
) -> list[BaseMessage]:
    """Convert stored chat history into LangChain messages for the model.

    Only the most recent ``max_history_messages`` entries are included,
    preceded by the system prompt (or the default one if it is blank).
    """
    system = system_prompt.strip() or settings.default_system_prompt
    recent = list(history)[-settings.max_history_messages :]
    messages: list[BaseMessage] = [SystemMessage(content=system)]
    for msg in recent:
        message_cls = HumanMessage if msg["role"] == "user" else AIMessage
        messages.append(message_cls(content=msg["content"]))
    return messages

# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
GENERATION_SETTINGS = ("temperature", "num_ctx", "system_prompt")


def default_generation_settings() -> dict[str, object]:
    return {
        "temperature": settings.default_temperature,
        "num_ctx": settings.default_num_ctx,
        "system_prompt": settings.default_system_prompt,
    }


def init_session_state() -> None:
    """Seed session state with defaults on the first run.

    ``chat_id`` is the open chat's id, or None for a new chat that hasn't been
    saved yet (it's saved after the first message).
    """
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("chat_id", None)
    for key, value in default_generation_settings().items():
        st.session_state.setdefault(key, value)


def load_drafts() -> None:
    """Copy the saved settings into the dialog's draft widgets (before opening)."""
    for key in GENERATION_SETTINGS:
        st.session_state[f"draft_{key}"] = st.session_state[key]


def reset_drafts() -> None:
    """Put the dialog's draft widgets back to the defaults from .env."""
    for key, value in default_generation_settings().items():
        st.session_state[f"draft_{key}"] = value


def save_drafts() -> None:
    """Write the dialog's draft values back to the saved settings."""
    for key in GENERATION_SETTINGS:
        st.session_state[key] = st.session_state[f"draft_{key}"]


@st.dialog("Settings", icon=":material/tune:", width="medium", on_dismiss="rerun")
def settings_dialog() -> None:
    """Modal for generation settings. Changes apply only when saved."""
    st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        step=0.1,
        key="draft_temperature",
        help="Lower = more focused, higher = more creative.",
    )
    st.slider(
        "Context size (tokens)",
        min_value=512,
        max_value=8192,
        step=512,
        key="draft_num_ctx",
        help="Larger context remembers more of the conversation but uses more memory.",
    )
    st.text_area(
        "System prompt",
        height=140,
        key="draft_system_prompt",
        help="Instructions the assistant follows for every turn.",
    )

    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button("Reset to defaults", type="tertiary", on_click=reset_drafts)
        if st.button("Cancel"):
            st.rerun()
        if st.button("Save", type="primary", on_click=save_drafts):
            st.rerun()


def ensure_valid_model(available_models: list[str]) -> None:
    """Keep the chosen model if it's still available, otherwise fall back."""
    if st.session_state.get("model") not in available_models:
        st.session_state.model = (
            settings.default_model
            if settings.default_model in available_models
            else available_models[0]
        )


# --------------------------------------------------------------------------- #
# Chat history (callbacks run before the rerun, so they may change widget state)
# --------------------------------------------------------------------------- #
def start_new_chat() -> None:
    st.session_state.chat_id = None
    st.session_state.messages = []


def open_chat(chat_id: str) -> None:
    chat = store.get(chat_id)
    if chat is None:  # deleted elsewhere (e.g. another tab)
        start_new_chat()
        return
    st.session_state.chat_id = chat.id
    st.session_state.messages = list(chat.messages)
    if chat.model:
        # Switch back to the chat's model; ensure_valid_model() falls back if
        # it's no longer installed.
        st.session_state.model = chat.model


def rename_chat(chat_id: str) -> None:
    title = " ".join(st.session_state[f"rename_{chat_id}"].split())
    chat = store.get(chat_id)
    if chat is not None and title:
        chat.title = title
        store.save(chat)


def delete_chat(chat_id: str) -> None:
    store.delete(chat_id)
    if st.session_state.chat_id == chat_id:
        start_new_chat()


def save_current_chat() -> bool:
    """Save the open conversation. Returns True if a new chat file was created."""
    messages: list[ChatMessage] = st.session_state.messages
    if not messages:
        return False
    chat_id = st.session_state.chat_id
    chat = store.get(chat_id) if chat_id else None
    created = chat is None
    if chat is None:
        first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
        chat = store.create(title=make_title(first_user))
    chat.messages = list(messages)
    chat.model = st.session_state.model
    chat.updated_at = now_iso()
    store.save(chat)
    st.session_state.chat_id = chat.id
    return created


def render_chat_row(chat_id: str, title: str, active: bool) -> None:
    """One history entry: the title (opens the chat) and a ⋯ menu."""
    with st.container(
        horizontal=True,
        gap=None,
        vertical_alignment="center",
        wrap=False,
        key=f"chat-row-{chat_id}",
    ):
        st.button(
            title,
            key=f"open_{chat_id}",
            type="secondary" if active else "tertiary",
            width="stretch",
            on_click=open_chat,
            args=(chat_id,),
        )
        with st.popover("", icon=":material/more_horiz:", type="tertiary"):
            st.text_input("Name", value=title, key=f"rename_{chat_id}")
            with st.container(horizontal=True):
                st.button(
                    "Rename",
                    key=f"do_rename_{chat_id}",
                    icon=":material/edit:",
                    on_click=rename_chat,
                    args=(chat_id,),
                )
                st.button(
                    "Delete",
                    key=f"delete_{chat_id}",
                    icon=":material/delete:",
                    on_click=delete_chat,
                    args=(chat_id,),
                )


def render_history_sidebar() -> None:
    """Sidebar with a New chat button and saved chats grouped by date."""
    with st.sidebar, st.container(key="chat-history"):
        st.button(
            "New chat",
            icon=":material/edit_square:",
            width="stretch",
            on_click=start_new_chat,
            key="sidebar_new_chat",
        )
        chats = store.list()
        if not chats:
            st.caption("Your chats will appear here.")
            return
        for label, group in group_by_date(chats):
            st.caption(label)
            for chat in group:
                render_chat_row(chat.id, chat.title, chat.id == st.session_state.chat_id)


def render_top_actions() -> None:
    """Render the New chat and Settings buttons pinned to the top-right corner."""
    with st.container(horizontal=True, gap="small", key="top-actions"):
        st.button(
            "New chat",
            icon=":material/edit_square:",
            type="tertiary",
            on_click=start_new_chat,
            help="Start a new conversation",
        )
        open_settings = st.button(
            "Settings",
            icon=":material/tune:",
            type="tertiary",
            on_click=load_drafts,
            help="Temperature, context size and system prompt",
        )
    if open_settings:
        settings_dialog()


def render_composer() -> str | None:
    """Render the message box, with the model picker inside it, at the bottom.

    The picker is placed inside the message box by CSS (see styles/chat.css).
    Returns the submitted message, if any.
    """
    available_models = list_available_models(
        settings.ollama_url, settings.ollama_timeout_seconds, settings.default_model
    )
    ensure_valid_model(available_models)

    with st.bottom, st.container(key="composer"):
        user_input = st.chat_input("Type your message…")
        st.selectbox(
            "Model",
            options=available_models,
            key="model",
            label_visibility="collapsed",
            width=210,
            help="Ollama model used for the next reply.",
        )
    return user_input


def render_history(messages: list[ChatMessage]) -> None:
    """Show the conversation so far, or a welcome note if it's empty."""
    if not messages:
        with st.chat_message("assistant"):
            st.markdown(render_template("welcome.md"))
        return
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def show_thinking(placeholder: DeltaGenerator, label: str) -> None:
    """Show the animated "thinking" indicator in ``placeholder``."""
    placeholder.markdown(
        render_template("thinking.html", label=label), unsafe_allow_html=True
    )


def text_with_indicator(
    chunks: Iterable[BaseMessageChunk], indicator: DeltaGenerator
) -> Iterator[str]:
    """Yield the reply's text, keeping ``indicator`` up until the first words.

    While a reasoning model is still thinking (reasoning chunks, no text yet),
    the indicator's label switches to "Reasoning".
    """
    started = False
    reasoning = False
    for chunk in chunks:
        if text := chunk.text:
            if not started:
                indicator.empty()
                started = True
            yield text
        elif not started and not reasoning and chunk.additional_kwargs.get(
            "reasoning_content"
        ):
            reasoning = True
            show_thinking(indicator, "Reasoning")
    indicator.empty()  # in case the model returned no text at all


def stream_reply(messages: list[ChatMessage]) -> str:
    """Stream the assistant's reply into the chat and return its full text.

    An animated indicator shows until the first words arrive. Returns an empty
    string (after showing an error) if the model call fails.
    """
    llm_messages = to_langchain_messages(messages, st.session_state.system_prompt)
    with st.chat_message("assistant"):
        indicator = st.empty()
        show_thinking(indicator, "Thinking")
        try:
            llm = build_llm(
                model=st.session_state.model,
                temperature=st.session_state.temperature,
                num_ctx=st.session_state.num_ctx,
            )
            response = st.write_stream(
                text_with_indicator(llm.stream(llm_messages), indicator)
            )
        # Ollama errors (e.g. model not found) and network failures are shown
        # in the chat; bugs in the app itself still raise normally.
        except (ollama.ResponseError, httpx.HTTPError, OSError) as exc:
            indicator.empty()
            st.error(
                render_template("model_error.md", model=st.session_state.model, error=exc)
            )
            return ""
    # write_stream returns a str for pure-text streams, a list otherwise.
    return response if isinstance(response, str) else ""


def handle_user_input(user_input: str | None) -> None:
    """Answer a newly submitted message and record both turns."""
    if not user_input:
        return

    messages: list[ChatMessage] = st.session_state.messages
    messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    reply = stream_reply(messages)
    # Keep the reply only if the assistant actually produced text.
    if reply.strip():
        messages.append({"role": "assistant", "content": reply})

    # A brand-new chat must show up in the sidebar, which was drawn before
    # this message arrived, so redraw the page once.
    if save_current_chat():
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title=settings.app_title, page_icon=settings.app_icon, layout="centered"
    )
    load_styles()

    init_session_state()
    render_history_sidebar()
    render_top_actions()

    st.markdown(
        render_template("header.html", icon=settings.app_icon, title=settings.app_title),
        unsafe_allow_html=True,
    )
    render_history(st.session_state.messages)
    user_input = render_composer()
    handle_user_input(user_input)


main()
