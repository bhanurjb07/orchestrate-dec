"""Gemini provider: the google-genai SDK behind the neutral LLMClient interface.

Automatic function calling is disabled; the caller runs tools. A reply is kept as the model Content
in JSON (thought signatures as base64) and replayed unchanged.
"""

from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import errors, types

from agent.llm import LLMClient, LLMError, LLMResponse, full_usage, is_timeout, jsonable
from agent.messages import AssistantTurn, Message, ToolResults, UserImage, UserText

RETRYABLE_CODES = {429, 500, 503}


def function_declarations(specs: list[dict]) -> list[types.FunctionDeclaration]:
    """Neutral tool specs (tools.tool_specs()) to Gemini FunctionDeclarations."""
    declarations = []
    for spec in specs:
        params = spec.get("parameters") or {}
        has_params = bool(params.get("properties"))
        declarations.append(types.FunctionDeclaration(
            name=spec["name"], description=spec["description"],
            parameters=types.Schema.model_validate(params) if has_params else None))
    return declarations


def retry_delay_s(err: errors.APIError) -> float | None:
    """The RetryInfo delay the API returned, in seconds, if any."""
    details = err.details if isinstance(err.details, dict) else {}
    for item in details.get("error", {}).get("details", []) or []:
        delay = str(item.get("retryDelay", "")) if isinstance(item, dict) else ""
        if delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


def _usage(metadata: Any) -> dict:
    """Token counts from usage_metadata (missing counts are 0). prompt_token_count already includes
    the cached tokens; Gemini's implicit cache has no write charge."""
    get = lambda name: int(getattr(metadata, name, None) or 0)  # noqa: E731
    return full_usage(input_tokens=get("prompt_token_count"), output_tokens=get("candidates_token_count"),
                      thinking_tokens=get("thoughts_token_count"), cached_tokens=get("cached_content_token_count"))


def to_contents(conversation: list[Message]) -> list[types.Content]:
    """Neutral messages to Gemini Contents; consecutive user-side messages share one Content."""
    contents: list[types.Content] = []
    user_parts: list[types.Part] = []

    def flush() -> None:
        if user_parts:
            contents.append(types.Content(role="user", parts=list(user_parts)))
            user_parts.clear()

    for message in conversation:
        if isinstance(message, UserText):
            user_parts.append(types.Part(text=message.text))
        elif isinstance(message, UserImage):
            user_parts.append(types.Part(inline_data=types.Blob(data=message.data, mime_type=message.mime_type)))
        elif isinstance(message, ToolResults):
            user_parts.extend(types.Part(function_response=types.FunctionResponse(
                name=r.name, id=r.call_id, response=r.output)) for r in message.results)
        elif isinstance(message, AssistantTurn):
            if message.provider != GeminiClient.name:
                raise LLMError(f"cannot replay a {message.provider} turn to Gemini")
            flush()
            contents.extend(types.Content.model_validate(item) for item in message.items)
    flush()
    return contents


def build_response(content: types.Content, usage: dict, latency_s: float, from_cache: bool,
                   attempts: int, want_json: bool) -> LLMResponse:
    """Normalize a model Content into an LLMResponse."""
    parts = content.parts or []
    text = "".join(p.text for p in parts if p.text and not p.thought)
    calls = [{"name": p.function_call.name, "args": dict(p.function_call.args or {}), "id": p.function_call.id}
             for p in parts if p.function_call]
    parsed = None
    if want_json and text:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    return LLMResponse(text=text, parsed=parsed, function_calls=calls, items=[jsonable(content)],
                       usage=full_usage(**usage), latency_s=latency_s, from_cache=from_cache, attempts=attempts,
                       provider=GeminiClient.name, raw=content)


class GeminiClient(LLMClient):
    """Gemini generate_content behind the shared cache, limiter, retries, budget and receipts."""

    name = "gemini"

    def _client(self) -> Any:
        """The SDK client, created on first live call with SDK retries turned off."""
        with self._sdk_lock:
            if self._sdk is None:
                if not self.config.api_key:
                    raise LLMError("GEMINI_API_KEY is not set; set it or use LLM_OFFLINE=1 with a filled cache")
                self._sdk = genai.Client(api_key=self.config.api_key, http_options=types.HttpOptions(
                    timeout=int(self.config.timeout_s * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1)))
            return self._sdk

    def _key_extra(self, options: dict) -> tuple:
        level = options.get("thinking_level")
        return (None if level is None else {"thinking_level": level},)

    def _send(self, model, system, conversation, tools, schema, temperature, max_output_tokens, options):
        config = self._generate_config(system, tools, schema, temperature, max_output_tokens,
                                       options.get("thinking_level"))
        raw = self._client().models.generate_content(model=model, contents=to_contents(conversation), config=config)
        content = raw.candidates[0].content if raw.candidates and raw.candidates[0].content \
            else types.Content(role="model", parts=[])
        return [jsonable(content)], _usage(raw.usage_metadata)

    def _retry_hint(self, err: BaseException) -> tuple[bool, float | None]:
        if isinstance(err, errors.APIError):
            return err.code in RETRYABLE_CODES, retry_delay_s(err)
        return is_timeout(err), None

    def _parse(self, items, usage, latency_s, from_cache, attempts, want_json) -> LLMResponse:
        content = types.Content.model_validate(items[0]) if items else types.Content(role="model", parts=[])
        return build_response(content, usage, latency_s, from_cache, attempts, want_json)

    def _generate_config(self, system_instruction: str | None, tools: list[dict] | None,
                         response_schema: dict | None, temperature: float,
                         max_output_tokens: int, thinking_level: str | None = None) -> types.GenerateContentConfig:
        """The SDK request config with automatic function calling disabled."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction, temperature=temperature,
            max_output_tokens=max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        if thinking_level is not None:
            config.thinking_config = types.ThinkingConfig(thinking_level=thinking_level.upper())
        if tools:
            config.tools = [types.Tool(function_declarations=function_declarations(tools))]
        if response_schema is not None:
            config.response_mime_type = "application/json"
            config.response_schema = types.Schema.model_validate(response_schema)
        return config


GeminiProvider = GeminiClient
