"""Provider-neutral conversation format for the agent loop.

A conversation is a list of messages in order:

- UserText: text from our side (the opening instruction, a reminder).
- AssistantTurn: one model reply. `items` are the provider's own reply objects as plain JSON
  (Gemini: the Content with its thought signatures; Anthropic: the content blocks with thinking
  signatures). The loop never reads or edits them; the same provider replays them unchanged.
- ToolResults: the answers to every function call of the preceding AssistantTurn, in call order,
  each with the provider's call id.

Each provider translates this list into its own request format. Plain strings are accepted as
UserText for convenience.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Union


@dataclass(frozen=True)
class UserText:
    """Text from our side of the conversation."""
    text: str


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


Message = Union[UserText, AssistantTurn, ToolResults]


def normalize(conversation: Iterable[Any]) -> list[Message]:
    """Messages with plain strings turned into UserText; anything else is refused."""
    out: list[Message] = []
    for message in conversation:
        if isinstance(message, str):
            out.append(UserText(message))
        elif isinstance(message, (UserText, AssistantTurn, ToolResults)):
            out.append(message)
        else:
            raise TypeError(f"not a conversation message: {type(message).__name__}")
    return out


def message_json(message: Message) -> dict:
    """One message as plain JSON (used for cache keys and size estimates)."""
    if isinstance(message, UserText):
        return {"user_text": message.text}
    if isinstance(message, AssistantTurn):
        return {"assistant": message.provider, "items": list(message.items)}
    return {"tool_results": [{"call_id": r.call_id, "name": r.name, "output": r.output} for r in message.results]}


def to_json(conversation: Iterable[Any]) -> list[dict]:
    """The whole conversation as plain JSON."""
    return [message_json(m) for m in normalize(conversation)]


def chars(messages: Iterable[Any]) -> int:
    """Characters of the compact JSON of some messages (for a ~4 chars/token estimate)."""
    return len(json.dumps(to_json(messages), ensure_ascii=False, separators=(",", ":"), default=str))
