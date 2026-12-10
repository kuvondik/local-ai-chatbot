from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pytest

from chat_store import TITLE_MAX_CHARS, Chat, ChatStore, group_by_date, make_title


def local_iso(day: date, hour: int = 12) -> str:
    """An ISO timestamp at ``hour`` o'clock local time on ``day``."""
    return datetime(day.year, day.month, day.day, hour).astimezone().isoformat()


def chat_updated_on(day: date, title: str = "chat") -> Chat:
    stamp = local_iso(day)
    return Chat(id="0" * 32, title=title, created_at=stamp, updated_at=stamp)


# --------------------------------------------------------------------------- #
# make_title
# --------------------------------------------------------------------------- #
def test_make_title_collapses_whitespace() -> None:
    assert make_title("  What is\n\tthe   weather? ") == "What is the weather?"


def test_make_title_truncates_long_text_with_ellipsis() -> None:
    title = make_title("word " * 30)
    assert len(title) <= TITLE_MAX_CHARS
    assert title.endswith("…")
    assert not title[:-1].endswith(" ")


def test_make_title_keeps_text_at_the_limit() -> None:
    text = "x" * TITLE_MAX_CHARS
    assert make_title(text) == text


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_make_title_falls_back_for_blank_text(text: str) -> None:
    assert make_title(text) == "New chat"


# --------------------------------------------------------------------------- #
# ChatStore
# --------------------------------------------------------------------------- #
@pytest.fixture
def store(tmp_path: Path) -> ChatStore:
    return ChatStore(tmp_path / "chats")


def test_create_returns_unsaved_chat(store: ChatStore) -> None:
    chat = store.create(title="Hello", model="m")
    assert len(chat.id) == 32
    assert chat.title == "Hello"
    assert chat.model == "m"
    assert chat.messages == []
    assert chat.created_at == chat.updated_at
    assert store.get(chat.id) is None


def test_save_and_get_round_trip(store: ChatStore) -> None:
    chat = store.create(title="Привет 👋")
    chat.messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    store.save(chat)

    assert store.get(chat.id) == chat
    path = store.directory / f"{chat.id}.json"
    assert "Привет 👋" in path.read_text(encoding="utf-8")  # stored unescaped


def test_save_creates_directory_and_leaves_no_temp_file(store: ChatStore) -> None:
    assert not store.directory.exists()
    store.save(store.create(title="x"))
    assert [p.suffix for p in store.directory.iterdir()] == [".json"]


def test_save_overwrites_existing_chat(store: ChatStore) -> None:
    chat = store.create(title="old")
    store.save(chat)
    chat.title = "new"
    store.save(chat)
    assert store.get(chat.id).title == "new"
    assert len(store.list()) == 1


def test_get_unknown_or_invalid_id_returns_none(store: ChatStore) -> None:
    assert store.get("f" * 32) is None
    assert store.get("../../etc/passwd") is None


def test_get_skips_corrupt_file(store: ChatStore) -> None:
    store.directory.mkdir(parents=True)
    (store.directory / f"{'a' * 32}.json").write_text("{not json", encoding="utf-8")
    (store.directory / f"{'b' * 32}.json").write_text(
        json.dumps({"unexpected": "fields"}), encoding="utf-8"
    )
    assert store.get("a" * 32) is None
    assert store.get("b" * 32) is None
    assert store.list() == []


def test_list_is_empty_without_directory(store: ChatStore) -> None:
    assert store.list() == []


def test_list_sorts_most_recently_updated_first(store: ChatStore) -> None:
    for title, updated in [
        ("middle", "2026-01-02T00:00:00+00:00"),
        ("newest", "2026-01-03T00:00:00+00:00"),
        ("oldest", "2026-01-01T00:00:00+00:00"),
    ]:
        chat = store.create(title=title)
        chat.updated_at = updated
        store.save(chat)

    assert [c.title for c in store.list()] == ["newest", "middle", "oldest"]


def test_list_ignores_files_with_invalid_names(store: ChatStore) -> None:
    store.save(store.create(title="real"))
    (store.directory / "notes.json").write_text("{}", encoding="utf-8")
    assert [c.title for c in store.list()] == ["real"]


def test_delete_removes_chat_and_ignores_missing(store: ChatStore) -> None:
    chat = store.create(title="bye")
    store.save(chat)
    store.delete(chat.id)
    assert store.get(chat.id) is None
    store.delete(chat.id)  # already gone: no error


@pytest.mark.parametrize("bad_id", ["../outside", "ABCDEF" * 6, "", "a" * 31])
def test_invalid_ids_are_rejected_for_writes(store: ChatStore, bad_id: str) -> None:
    chat = store.create(title="x")
    chat.id = bad_id
    with pytest.raises(ValueError, match="Invalid chat id"):
        store.save(chat)
    with pytest.raises(ValueError, match="Invalid chat id"):
        store.delete(bad_id)


# --------------------------------------------------------------------------- #
# group_by_date
# --------------------------------------------------------------------------- #
TODAY = date(2026, 3, 15)


@pytest.mark.parametrize(
    ("day", "label"),
    [
        (date(2026, 3, 15), "Today"),
        (date(2026, 3, 14), "Yesterday"),
        (date(2026, 3, 13), "Previous 7 days"),
        (date(2026, 3, 9), "Previous 7 days"),
        (date(2026, 3, 8), "Previous 30 days"),
        (date(2026, 2, 14), "Previous 30 days"),
        (date(2026, 2, 13), "Older"),
        (date(2025, 1, 1), "Older"),
    ],
)
def test_group_by_date_labels(day: date, label: str) -> None:
    assert group_by_date([chat_updated_on(day)], today=TODAY) == [
        (label, [chat_updated_on(day)])
    ]


def test_group_by_date_keeps_order_and_groups_neighbours() -> None:
    chats = [
        chat_updated_on(date(2026, 3, 15), "a"),
        chat_updated_on(date(2026, 3, 15), "b"),
        chat_updated_on(date(2026, 3, 14), "c"),
        chat_updated_on(date(2026, 1, 1), "d"),
    ]
    grouped = [
        (label, [c.title for c in group])
        for label, group in group_by_date(chats, today=TODAY)
    ]
    assert grouped == [("Today", ["a", "b"]), ("Yesterday", ["c"]), ("Older", ["d"])]


def test_group_by_date_empty() -> None:
    assert group_by_date([], today=TODAY) == []
