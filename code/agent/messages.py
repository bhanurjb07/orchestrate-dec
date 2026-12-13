"""Provider-neutral conversation format for the agent loop.

A conversation is a list of messages in order:

- UserText: text from our side (the opening instruction, a reminder).
- UserImage: an image from our side (raw bytes + MIME type), e.g. a creative or a video frame.
  UserText and UserImage messages in a row form one user message, in order.
- AssistantTurn: one model reply. `items` are the provider's own reply objects as plain JSON
  (Gemini: the Content with its thought signatures; Anthropic: the content blocks with thinking
  signatures). The loop never reads or edits them; the same provider replays them unchanged.
- ToolResults: the answers to every function call of the preceding AssistantTurn, in call order,
  each with the provider's call id.

Each provider translates this list into its own request format. Plain strings are accepted as
UserText for convenience.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Union


@dataclass(frozen=True)
class UserText:
    """Text from our side of the conversation."""
    text: str


IMAGE_MIME_TYPES = ("image/jpeg", "image/png", "image/gif", "image/webp")
IMAGE_TOKEN_ESTIMATE = 1_600  # an upper-range guess per image for size and cost estimates


@dataclass(frozen=True)
class UserImage:
    """An image from our side: raw bytes and their MIME type."""
    data: bytes
    mime_type: str = "image/jpeg"

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes) or not self.data:
            raise TypeError("UserImage.data must be non-empty bytes")
        if self.mime_type not in IMAGE_MIME_TYPES:
            raise ValueError(f"unsupported image type {self.mime_type!r}")

    def __repr__(self) -> str:  # never dump the bytes into logs or traces
        return f"UserImage({self.mime_type}, {len(self.data)} bytes, sha256={self.sha256[:12]})"

    @property
    def sha256(self) -> str:
        """Hex digest of the bytes (identifies the image in cache keys)."""
        return hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class AssistantTurn:
    """One model reply, kept as the provider's opaque JSON items for exact replay."""
    provider: str
    items: tuple


@dataclass(frozen=True)
class ToolResult:
    """The output of one function call."""
    call_id: str | None
    name: str
    output: dict


@dataclass(frozen=True)
class ToolResults:
    """All tool results for one assistant turn, in call order."""
    results: tuple[ToolResult, ...]


Message = Union[UserText, UserImage, AssistantTurn, ToolResults]


def normalize(conversation: Iterable[Any]) -> list[Message]:
    """Messages with plain strings turned into UserText; anything else is refused."""
    out: list[Message] = []
    for message in conversation:
        if isinstance(message, str):
            out.append(UserText(message))
        elif isinstance(message, (UserText, UserImage, AssistantTurn, ToolResults)):
            out.append(message)
        else:
            raise TypeError(f"not a conversation message: {type(message).__name__}")
    return out


def message_json(message: Message) -> dict:
    """One message as plain JSON (used for cache keys and size estimates). An image is its type,
    size and sha256, never its bytes."""
    if isinstance(message, UserText):
        return {"user_text": message.text}
    if isinstance(message, UserImage):
        return {"user_image": message.mime_type, "bytes": len(message.data), "sha256": message.sha256}
    if isinstance(message, AssistantTurn):
        return {"assistant": message.provider, "items": list(message.items)}
    return {"tool_results": [{"call_id": r.call_id, "name": r.name, "output": r.output} for r in message.results]}


def to_json(conversation: Iterable[Any]) -> list[dict]:
    """The whole conversation as plain JSON."""
    return [message_json(m) for m in normalize(conversation)]


def image_count(messages: Iterable[Any]) -> int:
    """How many images the messages carry."""
    return sum(isinstance(m, UserImage) for m in normalize(messages))


def chars(messages: Iterable[Any]) -> int:
    """Characters of the compact JSON of some messages (for a ~4 chars/token estimate); each image
    counts as IMAGE_TOKEN_ESTIMATE tokens."""
    messages = normalize(messages)
    text = len(json.dumps(to_json(messages), ensure_ascii=False, separators=(",", ":"), default=str))
    return text + 4 * IMAGE_TOKEN_ESTIMATE * image_count(messages)
