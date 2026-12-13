"""Anthropic provider: the official anthropic SDK (Messages API) behind the neutral LLMClient interface.

- Tools: neutral specs become {name, description, input_schema}. Gemini's `nullable` keyword becomes
  a JSON Schema type union. Parallel tool use stays on (the API default).
- Replay: a reply is kept as its content blocks in JSON (text, tool_use, thinking with signature) and
  sent back unchanged as the assistant message. Only keys the API does not accept on input are
  dropped, judged from the SDK's block param types.
- Tool results: every tool_use of an assistant turn is answered with a tool_result (same
  tool_use_id, same order) in ONE following user message; a reminder text goes after them in that
  message.
- Prompt caching: cache_control breakpoints on the last tool, the system prompt and the last block of
  the newest message, so each turn reads the previous turn's prefix from cache. The breakpoints are
  added when the request is built, never stored in the conversation.
- Thinking: thinking_budget 0 turns thinking off. Above 0 it turns on extended thinking; models that
  take only adaptive thinking (claude-haiku-5-5 and other 4.7+/5.x models reject budget_tokens) get
  {"type": "adaptive"} instead, so the budget is not enforced there.
- Structured output: output_config.format json_schema (native in the pinned SDK).
- No temperature: the pinned SDK sends API version 2026-10-21, which rejects sampling parameters.
- Retries: 408, 429, 500, 529 and connection/timeout errors, honouring retry-after; the SDK's own
  retries are off (max_retries=0). 400/401/403 and other errors raise at once.
"""

from __future__ import annotations

import base64
import copy
import json
from typing import Any

import anthropic
from anthropic.types import (RedactedThinkingBlockParam, TextBlockParam, ThinkingBlockParam,
                             ToolUseBlockParam)

from agent.llm import LLMClient, LLMError, LLMResponse, full_usage
from agent.messages import AssistantTurn, Message, ToolResults, UserImage, UserText

RETRYABLE_STATUS = {408, 429, 500, 529}
CACHE = {"type": "ephemeral"}
INPUT_KEYS = {"text": set(TextBlockParam.__annotations__), "tool_use": set(ToolUseBlockParam.__annotations__),
              "thinking": set(ThinkingBlockParam.__annotations__),
              "redacted_thinking": set(RedactedThinkingBlockParam.__annotations__)}
# Models that accept only adaptive thinking (budget_tokens is a 400) ...
ADAPTIVE_ONLY = ("claude-haiku-5", "claude-sonnet-5", "claude-opus-5", "claude-opus-4-7", "claude-opus-4-8",
                 "claude-fable", "claude-mythos")
# ... and how each one turns thinking off ("omit" = it cannot be turned off; send nothing).
THINKING_OFF = {"claude-sonnet-5-5": {"type": "between_tools"}, "claude-opus-5-5": "omit",
                "claude-fable": "omit", "claude-mythos": "omit"}


# ---------- conversion ----------

def json_schema(schema: dict, closed: bool = False) -> dict:
    """A Gemini-subset schema as JSON Schema: `nullable` becomes a type union; closed=True adds
    additionalProperties: false to every object (structured output)."""
    out = {k: v for k, v in schema.items() if k not in ("nullable", "properties", "items")}
    if schema.get("nullable"):
        out["type"] = [schema["type"], "null"]
        if "enum" in out:
            out["enum"] = [*out["enum"], None]
    if "properties" in schema:
        out["properties"] = {k: json_schema(v, closed) for k, v in schema["properties"].items()}
    if "items" in schema:
        out["items"] = json_schema(schema["items"], closed)
    if closed and schema.get("type") == "object":
        out["additionalProperties"] = False
    return out


def tool_definitions(specs: list[dict]) -> list[dict]:
    """Neutral tool specs to Anthropic tool definitions, in the same order."""
    return [{"name": s["name"], "description": s["description"],
             "input_schema": json_schema(s.get("parameters") or {"type": "object", "properties": {}})}
            for s in specs]


def input_block(block: dict) -> dict:
    """A returned content block as an input block: keys the API does not take on input are dropped."""
    allowed = INPUT_KEYS.get(block.get("type"))
    return dict(block) if allowed is None else {k: v for k, v in block.items() if k in allowed}


def to_messages(conversation: list[Message]) -> list[dict]:
    """Neutral messages to Messages API messages; user-side messages in a row share one message."""
    messages: list[dict] = []
    user: list[dict] = []

    def flush() -> None:
        if user:
            messages.append({"role": "user", "content": list(user)})
            user.clear()

    for message in conversation:
        if isinstance(message, UserText):
            user.append({"type": "text", "text": message.text})
        elif isinstance(message, UserImage):
            user.append({"type": "image", "source": {"type": "base64", "media_type": message.mime_type,
                                                     "data": base64.b64encode(message.data).decode("ascii")}})
        elif isinstance(message, ToolResults):
            user.extend({"type": "tool_result", "tool_use_id": r.call_id,
                         "content": json.dumps(r.output, ensure_ascii=False, separators=(",", ":")),
                         **({"is_error": True} if "error" in r.output else {})} for r in message.results)
        elif isinstance(message, AssistantTurn):
            if message.provider != AnthropicClient.name:
                raise LLMError(f"cannot replay a {message.provider} turn to Anthropic")
            flush()
            messages.append({"role": "assistant", "content": [input_block(b) for b in message.items]})
    flush()
    return messages


def with_cache_breakpoints(tools: list[dict], system: str | None, messages: list[dict]) -> tuple:
    """Copies of tools, system and messages with cache_control on the last tool, the system prompt and
    the last block of the newest message (3 of the 4 allowed breakpoints)."""
    tools = copy.deepcopy(tools)
    if tools:
        tools[-1]["cache_control"] = dict(CACHE)
    system_blocks = [{"type": "text", "text": system, "cache_control": dict(CACHE)}] if system else None
    messages = copy.deepcopy(messages)
    if messages and messages[-1]["role"] == "user" and messages[-1]["content"]:
        messages[-1]["content"][-1]["cache_control"] = dict(CACHE)
    return tools, system_blocks, messages


def thinking_param(model: str, budget: int | None, max_tokens: int) -> tuple[dict | None, int]:
    """(thinking parameter or None to omit it, max_tokens)."""
    if not budget:
        off = next((v for k, v in THINKING_OFF.items() if model.startswith(k)), {"type": "disabled"})
        return (None if off == "omit" else off), max_tokens
    if model.startswith(ADAPTIVE_ONLY):
        return {"type": "adaptive"}, max_tokens
    budget = max(1024, int(budget))
    return {"type": "enabled", "budget_tokens": budget}, max_tokens + budget  # max_tokens must exceed it


def parse_usage(usage: Any) -> dict:
    """Usage counts; input_tokens is the whole prompt (uncached + cache read + cache write) and
    thinking tokens are split out of output_tokens."""
    get = lambda obj, name: int(getattr(obj, name, None) or 0)  # noqa: E731
    read, write = get(usage, "cache_read_input_tokens"), get(usage, "cache_creation_input_tokens")
    output = get(usage, "output_tokens")
    thinking = min(get(getattr(usage, "output_tokens_details", None), "thinking_tokens"), output)
    return full_usage(input_tokens=get(usage, "input_tokens") + read + write, output_tokens=output - thinking,
                      thinking_tokens=thinking, cached_tokens=read, cache_write_tokens=write)


def retry_after_s(err: BaseException) -> float | None:
    """The retry-after header in seconds, if the error carries one."""
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


# ---------- client ----------

class AnthropicClient(LLMClient):
    """Anthropic messages.create behind the shared cache, limiter, retries, budget and receipts."""

    name = "anthropic"

    def _client(self) -> Any:
        """The SDK client, created on first live call with SDK retries turned off. Without
        ANTHROPIC_API_KEY the SDK resolves its other credentials (e.g. an `ant auth login` profile)."""
        with self._sdk_lock:
            if self._sdk is None:
                self._sdk = anthropic.Anthropic(api_key=self.config.anthropic_api_key or None,
                                                max_retries=0, timeout=self.config.timeout_s)
            return self._sdk

    def _key_extra(self, options: dict) -> tuple:
        return (self.name, {"thinking_budget": int(options.get("thinking_budget") or 0)})

    def build_request(self, model: str, system: str | None, conversation: list[Message],
                      tools: list[dict] | None, schema: dict | None, max_output_tokens: int,
                      options: dict) -> dict:
        """The keyword arguments for messages.create."""
        definitions, system_blocks, messages = with_cache_breakpoints(
            tool_definitions(tools or []), system, to_messages(conversation))
        thinking, max_tokens = thinking_param(model, options.get("thinking_budget"), max_output_tokens)
        request: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "messages": messages}
        if system_blocks:
            request["system"] = system_blocks
        if definitions:
            request["tools"] = definitions
        if thinking is not None:
            request["thinking"] = thinking
        if schema is not None:
            request["output_config"] = {"format": {"type": "json_schema", "schema": json_schema(schema, closed=True)}}
        return request

    def _send(self, model, system, conversation, tools, schema, temperature, max_output_tokens, options):
        request = self.build_request(model, system, conversation, tools, schema, max_output_tokens, options)
        message = self._client().messages.create(**request)
        items = [block.model_dump(mode="json", exclude_none=True) for block in message.content]
        return items, parse_usage(message.usage)

    def _retry_hint(self, err: BaseException) -> tuple[bool, float | None]:
        if isinstance(err, anthropic.APIStatusError):
            return err.status_code in RETRYABLE_STATUS, retry_after_s(err)
        if isinstance(err, anthropic.APIConnectionError):  # includes APITimeoutError
            return True, None
        return super()._retry_hint(err)

    def _parse(self, items, usage, latency_s, from_cache, attempts, want_json) -> LLMResponse:
        text = "".join(b.get("text", "") for b in items if b.get("type") == "text")
        calls = [{"name": b["name"], "args": dict(b.get("input") or {}), "id": b["id"]}
                 for b in items if b.get("type") == "tool_use"]
        parsed = None
        if want_json and text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
        return LLMResponse(text=text, parsed=parsed, function_calls=calls, items=list(items), usage=usage,
                           latency_s=latency_s, from_cache=from_cache, attempts=attempts,
                           provider=self.name, raw=list(items))
