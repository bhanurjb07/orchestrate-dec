"""Gemini transport: caching, rate limiting, retries, budget, circuit breaker and usage receipts.

No agent logic lives here. The caller runs tools itself: automatic function calling is disabled and
the model's Content (including thought signatures) is returned untouched for replay.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import errors, types

from agent.config import CODE_DIR, PRICES_FILE, Config

RETRYABLE_CODES = {429, 500, 503}
CIRCUIT_THRESHOLD = 3
MAX_BACKOFF_S = 60.0
RUNS_DIR = CODE_DIR / "runs"


class LLMError(Exception):
    """Base error for the transport layer."""


class CacheMiss(LLMError):
    """Offline mode and the request is not in the cache."""


class BudgetExceeded(LLMError):
    """The estimated cost of this call would pass LLM_BUDGET_USD."""


class ProviderUnavailable(LLMError):
    """The circuit breaker is open after repeated provider failures."""


@dataclass
class LLMResponse:
    """A normalized model reply."""
    text: str
    parsed: Any
    function_calls: list[dict]
    content: types.Content
    usage: dict
    latency_s: float
    from_cache: bool
    attempts: int = 0


# ---------- prices ----------

def load_prices(path: Path = PRICES_FILE) -> dict:
    """Per-model prices (USD per 1M tokens) from config/prices.json."""
    return json.loads(path.read_text(encoding="utf-8"))


def estimate_cost(prices: dict, model: str, input_tokens: int, output_tokens: int,
                  cached_tokens: int = 0) -> float:
    """USD cost of a call. input_tokens is the whole prompt (prompt_token_count); cached_tokens is the
    part of it served from Gemini's cache, billed at the cached rate (the input rate when none is
    listed). output_tokens must already include thinking tokens."""
    rate = prices.get("models", {}).get(model) or prices["default"]
    cached = min(max(cached_tokens, 0), input_tokens)
    cached_rate = rate.get("cached_input_per_1m_usd", rate["input_per_1m_usd"])
    return ((input_tokens - cached) * rate["input_per_1m_usd"] + cached * cached_rate
            + output_tokens * rate["output_per_1m_usd"]) / 1e6


# ---------- serialisation ----------

def jsonable(value: Any) -> Any:
    """SDK objects, lists and dicts to plain JSON (bytes such as thought signatures become base64)."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def cache_key(model: str, system_instruction: str | None, contents: Any, tools: Any,
              schema: Any, temperature: float, max_output_tokens: int,
              thinking_level: str | None = None) -> str:
    """sha256 over the canonical JSON of everything that shapes the reply. thinking_level joins the
    key only when set, so keys of calls without one are unchanged."""
    parts = [model, system_instruction, jsonable(contents), tools, schema, temperature, max_output_tokens]
    if thinking_level is not None:
        parts.append({"thinking_level": thinking_level})
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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


def _usage(metadata: Any) -> dict:
    """Token counts from usage_metadata (missing counts are 0)."""
    get = lambda name: int(getattr(metadata, name, None) or 0)  # noqa: E731
    return {"input_tokens": get("prompt_token_count"), "output_tokens": get("candidates_token_count"),
            "thinking_tokens": get("thoughts_token_count"), "cached_tokens": get("cached_content_token_count")}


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
    return LLMResponse(text=text, parsed=parsed, function_calls=calls, content=content, usage=usage,
                       latency_s=latency_s, from_cache=from_cache, attempts=attempts)


# ---------- cache ----------

class ResponseCache:
    """Append-only JSONL cache of model replies, safe across threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._records: dict[str, dict] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a truncated last line from an interrupted write
                self._records[record["key"]] = record

    def get(self, key: str) -> dict | None:
        """The cached record for a key, if any."""
        with self._lock:
            return self._records.get(key)

    def put(self, record: dict) -> None:
        """Store and append one record."""
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            prefix = "\n" if self._truncated() else ""
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(prefix + line + "\n")
            self._records[record["key"]] = record

    def _truncated(self) -> bool:
        """Whether the file is non-empty and lacks a final newline (an interrupted write)."""
        if not self.path.is_file() or self.path.stat().st_size == 0:
            return False
        with self.path.open("rb") as f:
            f.seek(-1, 2)
            return f.read(1) != b"\n"


# ---------- rate limiter ----------

class RateLimiter:
    """Sliding one-minute window of at most `rpm` requests per model."""

    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.rpm, self.clock, self.sleep = rpm, clock, sleep
        self._lock = threading.Lock()
        self._sent: dict[str, deque] = {}

    def acquire(self, model: str) -> None:
        """Block until a request to this model fits in the window."""
        if self.rpm <= 0:
            return
        while True:
            with self._lock:
                now = self.clock()
                sent = self._sent.setdefault(model, deque())
                while sent and now - sent[0] >= 60:
                    sent.popleft()
                if len(sent) < self.rpm:
                    sent.append(now)
                    return
                wait = 60 - (now - sent[0])
            self.sleep(max(wait, 0.01))


# ---------- client ----------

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


def is_timeout(err: BaseException) -> bool:
    """Timeouts from the SDK's HTTP stack or the standard library."""
    return isinstance(err, TimeoutError) or "timeout" in type(err).__name__.lower()


@dataclass
class _Ledger:
    """Budget and circuit-breaker state."""
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    consecutive_failures: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class GeminiClient:
    """Gemini generate_content with our own cache, limiter, retries, budget and receipts."""

    def __init__(self, config: Config, prices: dict | None = None, sdk_client: Any = None,
                 run_id: str | None = None, runs_dir: Path = RUNS_DIR,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 rng: Callable[[], float] = random.random) -> None:
        self.config = config
        self.prices = prices if prices is not None else load_prices()
        self.cache = ResponseCache(config.cache_path)
        self.limiter = RateLimiter(config.rpm, clock=clock, sleep=sleep)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = runs_dir / self.run_id
        self.sleep, self.clock, self.rng = sleep, clock, rng
        self.ledger = _Ledger()
        self._sdk = sdk_client
        self._sdk_lock = threading.Lock()
        self._receipt_lock = threading.Lock()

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

    def generate(self, model: str, system_instruction: str | None, contents: Any,
                 tools: list[dict] | None = None, response_schema: dict | None = None,
                 temperature: float = 0, max_output_tokens: int = 8192, purpose: str = "",
                 thinking_level: str | None = None) -> LLMResponse:
        """One model turn. tools are neutral specs (tools.tool_specs()); the caller runs them.
        thinking_level (minimal/low/medium/high) goes to Gemini's thinking config; None = model default."""
        key = cache_key(model, system_instruction, contents, tools, response_schema, temperature,
                        max_output_tokens, thinking_level)
        record = self.cache.get(key)
        if record is not None:
            self._receipt("cache_hits.jsonl", {"model": model, "purpose": purpose, "key": key[:16],
                                               **record["usage"]})
            return build_response(types.Content.model_validate(record["content"]), record["usage"],
                                  0.0, True, 0, response_schema is not None)
        if self.config.offline:
            raise CacheMiss(f"offline and no cached reply for {purpose or model} (key {key[:16]})")

        estimate = self._estimate(model, system_instruction, contents, tools, response_schema, max_output_tokens)
        self._reserve(estimate)
        try:
            response = self._call_with_retries(model, contents, self._generate_config(
                system_instruction, tools, response_schema, temperature, max_output_tokens, thinking_level),
                response_schema is not None)
        finally:
            with self.ledger.lock:
                self.ledger.reserved_usd -= estimate

        u = response.usage
        cost = estimate_cost(self.prices, model, u["input_tokens"], u["output_tokens"] + u["thinking_tokens"],
                             u["cached_tokens"])
        with self.ledger.lock:
            self.ledger.spent_usd += cost
        self.cache.put({"key": key, "model": model, "created": _now(), "usage": u,
                        "content": jsonable(response.content)})
        self._receipt("usage.jsonl", {"model": model, "purpose": purpose, **u, "cost_usd": round(cost, 6),
                                      "latency_s": round(response.latency_s, 3), "attempts": response.attempts})
        return response

    # --- steps of a live call ---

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

    def _estimate(self, model: str, system_instruction: str | None, contents: Any, tools: Any,
                  schema: Any, max_output_tokens: int) -> float:
        """Upper-bound cost guess: ~4 characters per input token, full output allowance."""
        chars = len(json.dumps([system_instruction, jsonable(contents), tools, schema], ensure_ascii=False))
        return estimate_cost(self.prices, model, chars // 4 + 1, max_output_tokens)

    def _reserve(self, estimate: float) -> None:
        """Refuse before calling when the budget or the circuit says no."""
        with self.ledger.lock:
            if self.ledger.consecutive_failures >= CIRCUIT_THRESHOLD:
                raise ProviderUnavailable(f"{self.ledger.consecutive_failures} consecutive provider failures")
            total = self.ledger.spent_usd + self.ledger.reserved_usd + estimate
            if total > self.config.budget_usd:
                raise BudgetExceeded(f"spent {self.ledger.spent_usd:.4f} + reserved "
                                     f"{self.ledger.reserved_usd:.4f} + this call {estimate:.4f} USD "
                                     f"> LLM_BUDGET_USD {self.config.budget_usd}")
            self.ledger.reserved_usd += estimate

    def _call_with_retries(self, model: str, contents: Any, config: types.GenerateContentConfig,
                           want_json: bool) -> LLMResponse:
        """generate_content with backoff on 429/500/503/timeouts; other errors raise at once."""
        client = self._client()
        attempts = 0
        while True:
            attempts += 1
            self.limiter.acquire(model)
            started = self.clock()
            try:
                raw = client.models.generate_content(model=model, contents=contents, config=config)
            except Exception as err:
                retryable = (isinstance(err, errors.APIError) and err.code in RETRYABLE_CODES) or is_timeout(err)
                if not retryable:
                    raise
                if attempts > self.config.max_retries:
                    with self.ledger.lock:
                        self.ledger.consecutive_failures += 1
                    raise
                hinted = retry_delay_s(err) if isinstance(err, errors.APIError) else None
                backoff = min(MAX_BACKOFF_S, 2 ** (attempts - 1)) * (0.5 + self.rng())
                self.sleep(max(hinted or 0.0, backoff))
                continue
            with self.ledger.lock:
                self.ledger.consecutive_failures = 0
            content = raw.candidates[0].content if raw.candidates and raw.candidates[0].content \
                else types.Content(role="model", parts=[])
            return build_response(content, _usage(raw.usage_metadata), self.clock() - started, False,
                                  attempts, want_json)

    def _receipt(self, name: str, entry: dict) -> None:
        """Append one usage line under runs/<run_id>/."""
        line = json.dumps({"timestamp": _now(), **entry}, ensure_ascii=False, separators=(",", ":"))
        with self._receipt_lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with (self.run_dir / name).open("a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")


def _now() -> str:
    """UTC timestamp in ISO-8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------- usage summary ----------

TOKEN_FIELDS = ("input_tokens", "output_tokens", "thinking_tokens", "cached_tokens")


def _read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file, skipping a truncated line."""
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def usage_summary(run_dir: Path) -> dict:
    """Per-model and total live calls, tokens and cost, plus cache hits (not billed)."""
    def blank() -> dict:
        return {"calls": 0, "cache_hits": 0, **{f: 0 for f in TOKEN_FIELDS}, "cost_usd": 0.0}
    models: dict[str, dict] = {}
    total = blank()
    for row in _read_jsonl(run_dir / "usage.jsonl"):
        for bucket in (models.setdefault(row["model"], blank()), total):
            bucket["calls"] += 1
            bucket["cost_usd"] += row.get("cost_usd", 0.0)
            for f in TOKEN_FIELDS:
                bucket[f] += row.get(f, 0)
    for row in _read_jsonl(run_dir / "cache_hits.jsonl"):
        for bucket in (models.setdefault(row["model"], blank()), total):
            bucket["cache_hits"] += 1
    for bucket in [*models.values(), total]:
        bucket["cost_usd"] = round(bucket["cost_usd"], 6)
    return {"models": models, "total": total}
