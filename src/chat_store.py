"""Saved conversations: one JSON file per chat in a local folder.

The folder is ``CHATBOT_CHATS_DIR`` (default: ``outputs/chats/`` in the project root).
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, TypedDict

TITLE_MAX_CHARS = 48
_CHAT_ID = re.compile(r"^[0-9a-f]{32}$")


class ChatMessage(TypedDict):
    """A single conversation entry."""

    role: Literal["user", "assistant"]
    content: str


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_title(text: str) -> str:
    """Turn the first user message into a short, single-line chat title."""
    title = " ".join(text.split())
    if len(title) > TITLE_MAX_CHARS:
        title = title[: TITLE_MAX_CHARS - 1].rstrip() + "…"
    return title or "New chat"


@dataclass
class Chat:
    id: str
    title: str
    created_at: str
    updated_at: str
    model: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)

    @property
    def updated_date(self) -> date:
        """The local calendar date the chat was last updated."""
        return datetime.fromisoformat(self.updated_at).astimezone().date()


class ChatStore:
    """Reads and writes chats as ``<directory>/<id>.json``."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, chat_id: str) -> Path:
        # Ids are generated here; reject anything else so a crafted id can't
        # point outside the chats folder.
        if not _CHAT_ID.match(chat_id):
            raise ValueError(f"Invalid chat id: {chat_id!r}")
        return self.directory / f"{chat_id}.json"

    def create(self, title: str, model: str | None = None) -> Chat:
        """Return a new, not yet saved chat."""
        now = now_iso()
        return Chat(id=uuid.uuid4().hex, title=title, created_at=now, updated_at=now, model=model)

    def get(self, chat_id: str) -> Chat | None:
        try:
            data = json.loads(self._path(chat_id).read_text(encoding="utf-8"))
            return Chat(**data)
        except (OSError, ValueError, TypeError):
            return None

    def list(self) -> list[Chat]:
        """All saved chats, most recently updated first. Unreadable files are skipped."""
        if not self.directory.is_dir():
            return []
        chats = [
            chat
            for path in self.directory.glob("*.json")
            if (chat := self.get(path.stem)) is not None
        ]
        return sorted(chats, key=lambda c: c.updated_at, reverse=True)

    def save(self, chat: Chat) -> None:
        """Write ``chat`` atomically, so a crash never leaves a half-written file."""
        path = self._path(chat.id)
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(chat), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def delete(self, chat_id: str) -> None:
        self._path(chat_id).unlink(missing_ok=True)


def group_by_date(chats: list[Chat], today: date | None = None) -> list[tuple[str, list[Chat]]]:
    """Group chats (already sorted newest first) under labels like "Today"."""
    today = today or date.today()

    def label(day: date) -> str:
        if day == today:
            return "Today"
        if day == today - timedelta(days=1):
            return "Yesterday"
        if day > today - timedelta(days=7):
            return "Previous 7 days"
        if day > today - timedelta(days=30):
            return "Previous 30 days"
        return "Older"

    groups: list[tuple[str, list[Chat]]] = []
    for chat in chats:
        name = label(chat.updated_date)
        if not groups or groups[-1][0] != name:
            groups.append((name, []))
        groups[-1][1].append(chat)
    return groups
