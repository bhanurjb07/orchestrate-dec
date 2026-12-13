"""Provider-independent LLM transport: cache, rate limiter, retries, budget, circuit breaker, receipts.

No agent logic and no provider SDK lives here. A provider (agent/providers/) subclasses LLMClient and
supplies four hooks: how to send one request, how to classify an error for retrying, how to turn its
reply items into an LLMResponse, and what goes into the cache key. Everything else is shared:

- a JSONL response cache keyed by sha256 of everything that shapes the reply (LLM_OFFLINE replays it);
- a per-model sliding-window rate limiter;
- retries with exponential backoff that honour the provider's retry hint;
- a USD budget reserved before each call and settled with the real usage;
- a circuit breaker that opens after repeated failures, cools down, then lets one trial call through;
- usage receipts under runs/<run_id>/ and usage_summary() over them.

Usage dict (every provider): input_tokens = the whole prompt (uncached + cache read + cache write),
output_tokens = visible output, thinking_tokens = reasoning output (billed as output),
cached_tokens = prompt tokens read from the provider's cache, cache_write_tokens = prompt tokens
written to it.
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

from agent.config import CODE_DIR, PRICES_FILE, Config
from agent.messages import IMAGE_TOKEN_ESTIMATE, AssistantTurn, Message, image_count, normalize, to_json

CIRCUIT_THRESHOLD = 3
MAX_BACKOFF_S = 60.0
RUNS_DIR = CODE_DIR / "runs"
TOKEN_FIELDS = ("input_tokens", "output_tokens", "thinking_tokens", "cached_tokens", "cache_write_tokens")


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
    """A normalized model reply.

    items: the provider's reply as plain JSON, replayed unchanged through `turn`.
    raw: the provider-native form rebuilt from items (Gemini Content, Anthropic block dicts).
    """
    text: str
    parsed: Any
    function_calls: list[dict]
    items: list
    usage: dict
    latency_s: float
    from_cache: bool
    attempts: int = 0
    provider: str = ""
    raw: Any = None

    @property
    def content(self) -> Any:
        """The provider-native reply (kept for callers written against the Gemini client)."""
        return self.raw

    @property
    def turn(self) -> AssistantTurn:
        """This reply as a conversation message, for exact replay on the next request."""
        return AssistantTurn(self.provider, tuple(self.items))


def full_usage(**counts: int) -> dict:
    """A usage dict with every TOKEN_FIELDS key (missing counts are 0)."""
    return {f: int(counts.get(f) or 0) for f in TOKEN_FIELDS}


# ---------- prices ----------

def load_prices(path: Path = PRICES_FILE) -> dict:
    """Per-model prices (USD per 1M tokens) from config/prices.json."""
    return json.loads(path.read_text(encoding="utf-8"))


def price_rates(prices: dict, model: str, prompt_tokens: int) -> dict:
    """The rate card for a model; for tiered models, the tier that covers this prompt size."""
    rate = prices.get("models", {}).get(model) or prices["default"]
    for tier in rate.get("tiers", []):
        if tier.get("max_prompt_tokens") is None or prompt_tokens <= tier["max_prompt_tokens"]:
            return {**rate, **tier}
    return rate


def estimate_cost(prices: dict, model: str, input_tokens: int, output_tokens: int,
                  cached_tokens: int = 0, cache_write_tokens: int = 0) -> float:
    """USD cost of a call.

    input_tokens is the whole prompt; it also picks the price tier. cached_tokens (cache reads) and
    cache_write_tokens are parts of it billed at their own rates (the input rate when none is
    listed); the rest is billed at the input rate. output_tokens must already include thinking.
    """
    rate = price_rates(prices, model, input_tokens)
    cached = min(max(cached_tokens, 0), input_tokens)
    written = min(max(cache_write_tokens, 0), input_tokens - cached)
    uncached = input_tokens - cached - written
    input_rate = rate["input_per_1m_usd"]
    return (uncached * input_rate
            + cached * rate.get("cached_input_per_1m_usd", input_rate)
            + written * rate.get("cache_write_per_1m_usd", input_rate)
            + output_tokens * rate["output_per_1m_usd"]) / 1e6


def usage_cost(prices: dict, model: str, usage: dict) -> float:
    """estimate_cost for a usage dict."""
    return estimate_cost(prices, model, usage["input_tokens"], usage["output_tokens"] + usage["thinking_tokens"],
                         usage.get("cached_tokens", 0), usage.get("cache_write_tokens", 0))


# ---------- cache key ----------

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
              schema: Any, temperature: float, max_output_tokens: int, *extra: Any) -> str:
    """sha256 over the canonical JSON of everything that shapes the reply. Extra values (provider
    name, thinking settings) join the key only when not None."""
    parts = [model, system_instruction, jsonable(contents), tools, schema, temperature, max_output_tokens]
    parts += [e for e in extra if e is not None]
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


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


# ---------- client base ----------

def is_timeout(err: BaseException) -> bool:
    """Timeouts from an SDK's HTTP stack or the standard library."""
    return isinstance(err, TimeoutError) or "timeout" in type(err).__name__.lower()


@dataclass
class _Ledger:
    """Budget and circuit-breaker state."""
    spent_usd: float = 0.0
    reserved_usd: float = 0.0
    consecutive_failures: int = 0
    opened_at: float | None = None     # clock time the circuit opened
    trial_in_flight: bool = False      # half-open: one trial call is running
    lock: threading.Lock = field(default_factory=threading.Lock)


class LLMClient:
    """Shared generate() pipeline; providers implement the hooks below."""

    name = "base"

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

    # --- provider hooks ---

    def _key_extra(self, options: dict) -> tuple:
        """Provider-specific values that shape the reply (thinking settings); None values are skipped."""
        return ()

    def _send(self, model: str, system: str | None, conversation: list[Message], tools: list[dict] | None,
              schema: dict | None, temperature: float, max_output_tokens: int, options: dict) -> tuple[list, dict]:
        """One live request: (reply items as plain JSON, usage dict)."""
        raise NotImplementedError

    def _retry_hint(self, err: BaseException) -> tuple[bool, float | None]:
        """(retryable, delay in seconds the provider asked for)."""
        return is_timeout(err), None

    def _parse(self, items: list, usage: dict, latency_s: float, from_cache: bool, attempts: int,
               want_json: bool) -> LLMResponse:
        """An LLMResponse from reply items."""
        raise NotImplementedError

    # --- the shared pipeline ---

    def generate(self, model: str, system_instruction: str | None, contents: Any,
                 tools: list[dict] | None = None, response_schema: dict | None = None,
                 temperature: float = 0, max_output_tokens: int = 8192, purpose: str = "",
                 **options: Any) -> LLMResponse:
        """One model turn. contents is a neutral conversation (agent/messages.py); tools are neutral
        specs (tools.tool_specs()); the caller runs them. options are provider settings such as
        thinking_level (Gemini) or thinking_budget (Anthropic); a provider ignores the ones it does
        not use."""
        conversation = normalize(contents)
        key = cache_key(model, system_instruction, to_json(conversation), tools, response_schema, temperature,
                        max_output_tokens, *self._key_extra(options))
        record = self.cache.get(key)
        want_json = response_schema is not None
        if record is not None:
            self._receipt("cache_hits.jsonl", {"provider": self.name, "model": model, "purpose": purpose,
                                               "key": key[:16], **record["usage"]})
            return self._parse(record["items"], full_usage(**record["usage"]), 0.0, True, 0, want_json)
        if self.config.offline:
            raise CacheMiss(f"offline and no cached reply for {purpose or model} (key {key[:16]})")

        estimate = self._estimate(model, system_instruction, conversation, tools, response_schema, max_output_tokens)
        trial = self._reserve(estimate)
        try:
            items, usage, latency, attempts = self._call_with_retries(
                model, lambda: self._send(model, system_instruction, conversation, tools, response_schema,
                                          temperature, max_output_tokens, options))
        finally:
            with self.ledger.lock:
                self.ledger.reserved_usd -= estimate
                if trial:
                    self.ledger.trial_in_flight = False
        usage = full_usage(**usage)
        cost = usage_cost(self.prices, model, usage)
        with self.ledger.lock:
            self.ledger.spent_usd += cost
        self.cache.put({"key": key, "provider": self.name, "model": model, "created": _now(), "usage": usage,
                        "items": items})
        self._receipt("usage.jsonl", {"provider": self.name, "model": model, "purpose": purpose, **usage,
                                      "cost_usd": round(cost, 6), "latency_s": round(latency, 3),
                                      "attempts": attempts})
        return self._parse(items, usage, latency, False, attempts, want_json)

    def estimate_prompt_tokens(self, system: str | None, conversation: Any, tools: Any) -> int:
        """~4 characters per token over the system instruction, tools and conversation."""
        conversation = normalize(conversation)
        chars = len(json.dumps([system, to_json(conversation), tools], ensure_ascii=False,
                               separators=(",", ":"), default=str))
        return chars // 4 + 1 + IMAGE_TOKEN_ESTIMATE * image_count(conversation)

    def _estimate(self, model: str, system: str | None, conversation: list[Message], tools: Any,
                  schema: Any, max_output_tokens: int) -> float:
        """Upper-bound cost guess: ~4 characters per input token, full output allowance, no cache."""
        prompt = self.estimate_prompt_tokens(system, conversation, [tools, schema])
        return estimate_cost(self.prices, model, prompt, max_output_tokens)

    def _reserve(self, estimate: float) -> bool:
        """Refuse before calling when the budget or the circuit says no. Returns True when this call
        is the half-open trial."""
        with self.ledger.lock:
            trial = False
            if self.ledger.consecutive_failures >= CIRCUIT_THRESHOLD:
                opened = self.ledger.opened_at if self.ledger.opened_at is not None else self.clock()
                waited = self.clock() - opened
                if waited < self.config.circuit_cooldown_s or self.ledger.trial_in_flight:
                    raise ProviderUnavailable(
                        f"circuit open after {self.ledger.consecutive_failures} consecutive provider failures "
                        f"({waited:.0f}s of {self.config.circuit_cooldown_s:.0f}s cool-down"
                        f"{', trial call running' if self.ledger.trial_in_flight else ''})")
                trial = True  # half-open: let exactly one call through
            total = self.ledger.spent_usd + self.ledger.reserved_usd + estimate
            if total > self.config.budget_usd:
                raise BudgetExceeded(f"spent {self.ledger.spent_usd:.4f} + reserved "
                                     f"{self.ledger.reserved_usd:.4f} + this call {estimate:.4f} USD "
                                     f"> LLM_BUDGET_USD {self.config.budget_usd}")
            self.ledger.reserved_usd += estimate
            self.ledger.trial_in_flight = self.ledger.trial_in_flight or trial
            return trial

    def _call_with_retries(self, model: str, send: Callable[[], tuple[list, dict]]) -> tuple[list, dict, float, int]:
        """send() with backoff on retryable errors; others raise at once."""
        attempts = 0
        while True:
            attempts += 1
            self.limiter.acquire(model)
            started = self.clock()
            try:
                items, usage = send()
            except Exception as err:
                retryable, hinted = self._retry_hint(err)
                if not retryable:
                    raise
                if attempts > self.config.max_retries:
                    self._record_failure()
                    raise
                backoff = min(MAX_BACKOFF_S, 2 ** (attempts - 1)) * (0.5 + self.rng())
                self.sleep(max(hinted or 0.0, backoff))
                continue
            with self.ledger.lock:
                self.ledger.consecutive_failures = 0
                self.ledger.opened_at = None
            return items, usage, self.clock() - started, attempts

    def _record_failure(self) -> None:
        """Count a failed call; (re)open the circuit at the threshold."""
        with self.ledger.lock:
            self.ledger.consecutive_failures += 1
            if self.ledger.consecutive_failures >= CIRCUIT_THRESHOLD:
                self.ledger.opened_at = self.clock()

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
