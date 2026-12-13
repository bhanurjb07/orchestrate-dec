"""Tests for the Gemini transport (agent/llm.py) with a fake SDK client: no network, no key."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from google.genai import errors, types  # noqa: E402

from agent.config import Config, parse_env_file  # noqa: E402
from agent.llm import (BudgetExceeded, CacheMiss, ProviderUnavailable,  # noqa: E402
                       ResponseCache, cache_key, estimate_cost, load_prices, usage_summary)
from agent.providers.gemini import GeminiClient, function_declarations  # noqa: E402
from agent.tools import tool_specs  # noqa: E402

SECRET = "AIza-TEST-SECRET-KEY-0123456789"
PRICES = {"default": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 2.0}, "models": {}}
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
SIGNATURE = b"\x00\x01opaque-thought-signature\xff"


def reply(parts: list[dict], prompt: int = 100, output: int = 20, thoughts: int = 5,
          cached: int = 0) -> types.GenerateContentResponse:
    """A fake SDK response with the given model parts."""
    return types.GenerateContentResponse.model_validate({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finish_reason": "STOP"}],
        "usage_metadata": {"prompt_token_count": prompt, "candidates_token_count": output,
                           "thoughts_token_count": thoughts, "cached_content_token_count": cached}})


def api_error(code: int, retry_delay: str | None = None) -> errors.APIError:
    """An SDK error as the API would raise it."""
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}] if retry_delay else []
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": f"fake {code}", "status": "X", "details": details}})


class FakeSDK:
    """Stands in for genai.Client: returns or raises scripted results and records calls."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[dict] = []
        self.models = self

    def generate_content(self, model, contents, config):
        """Pop the next scripted result."""
        self.calls.append({"model": model, "contents": contents, "config": config})
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
def make(tmp_path):
    """Build a client on a fake SDK with temp cache and runs dirs."""
    sleeps: list[float] = []

    def build(*results, **overrides):
        config = replace(Config(api_key=SECRET, rpm=0, cache_path=tmp_path / "cache" / "llm.jsonl"), **overrides)
        sdk = FakeSDK(*results)
        client = GeminiClient(config, prices=PRICES, sdk_client=sdk, run_id="t", runs_dir=tmp_path / "runs",
                              sleep=sleeps.append, rng=lambda: 0.5)
        return client, sdk

    build.sleeps = sleeps
    return build


def ask(client: GeminiClient, text: str = "hi", **kw):
    """One generate call with fixed arguments."""
    return client.generate("gemini-test", "system", [text], purpose="test", **kw)


def receipts(client: GeminiClient) -> list[dict]:
    """Live-call receipts written so far."""
    path = client.run_dir / "usage.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# ---------- cache ----------

def test_cache_hit_is_identical_and_not_billed(make) -> None:
    client, sdk = make(reply([{"text": '{"ok": true}'}]))
    live = ask(client, response_schema=SCHEMA)
    cached = ask(client, response_schema=SCHEMA)
    assert len(sdk.calls) == 1
    assert (live.from_cache, cached.from_cache) == (False, True)
    assert cached.parsed == live.parsed == {"ok": True}
    assert (cached.text, cached.usage, cached.function_calls) == (live.text, live.usage, live.function_calls)
    assert cached.content == live.content
    assert len(receipts(client)) == 1
    summary = usage_summary(client.run_dir)["total"]
    assert summary["calls"] == 1 and summary["cache_hits"] == 1
    assert summary["cost_usd"] == pytest.approx((100 * 1 + 25 * 2) / 1e6)


def test_cache_survives_restart_and_truncated_line(make, tmp_path) -> None:
    client, _ = make(reply([{"text": "a"}]))
    ask(client)
    with client.cache.path.open("a", encoding="utf-8") as f:
        f.write('{"key": "half-writ')
    reloaded = ResponseCache(client.cache.path)
    assert len(reloaded._records) == 1
    second, sdk = make(reply([{"text": "b"}]))
    assert ask(second).from_cache
    ask(second, "other prompt")
    assert len(sdk.calls) == 1 and len(ResponseCache(client.cache.path)._records) == 2


def test_offline_miss_raises_without_calling(make) -> None:
    client, sdk = make(reply([{"text": "x"}]), offline=True)
    with pytest.raises(CacheMiss):
        ask(client)
    assert sdk.calls == []


def test_function_call_with_thought_signature_round_trips(make) -> None:
    parts = [{"function_call": {"name": "get_request", "args": {}, "id": "call-1"},
              "thought_signature": SIGNATURE}]
    client, _ = make(reply(parts))
    live = ask(client, tools=tool_specs())
    assert live.function_calls == [{"name": "get_request", "args": {}, "id": "call-1"}]
    reloaded, sdk = make()
    cached = ask(reloaded, tools=tool_specs())
    assert cached.from_cache and sdk.calls == []
    part = cached.content.parts[0]
    assert part.thought_signature == SIGNATURE
    assert cached.content == live.content
    assert isinstance(cached.content, types.Content)


# ---------- retries, budget, circuit ----------

def test_429_then_success_retries_and_records_attempts(make) -> None:
    client, sdk = make(api_error(429, "7s"), reply([{"text": "ok"}]))
    response = ask(client)
    assert response.attempts == 2 and len(sdk.calls) == 2
    assert make.sleeps == [7.0]  # the API's retry delay beats our 1 s backoff
    assert receipts(client)[0]["attempts"] == 2


def test_timeout_is_retried(make) -> None:
    client, _ = make(TimeoutError("slow"), reply([{"text": "ok"}]))
    assert ask(client).attempts == 2


@pytest.mark.parametrize("code", [400, 401, 403])
def test_client_errors_do_not_retry(make, code) -> None:
    client, sdk = make(api_error(code), reply([{"text": "never"}]))
    with pytest.raises(errors.APIError):
        ask(client)
    assert len(sdk.calls) == 1 and make.sleeps == []
    assert client.ledger.consecutive_failures == 0


def test_gives_up_after_max_retries(make) -> None:
    client, sdk = make(*[api_error(503)] * 3, max_retries=2)
    with pytest.raises(errors.ServerError):
        ask(client)
    assert len(sdk.calls) == 3 and len(make.sleeps) == 2


def test_budget_refusal_happens_before_the_call(make) -> None:
    client, sdk = make(reply([{"text": "x"}]), budget_usd=0.0001)
    with pytest.raises(BudgetExceeded):
        ask(client, max_output_tokens=8192)
    assert sdk.calls == [] and client.ledger.reserved_usd == 0


def test_budget_counts_actual_spend(make) -> None:
    big = reply([{"text": "x"}], prompt=2_000_000, output=0, thoughts=0)  # $2 at $1/1M input
    client, sdk = make(big, big, reply([{"text": "z"}]), budget_usd=3.0)
    ask(client, "one")
    with pytest.raises(BudgetExceeded):
        ask(client, "two", max_output_tokens=600_000)  # 2 + 1.2 > 3
    assert len(sdk.calls) == 1 and client.ledger.spent_usd == pytest.approx(2.0)


def test_circuit_opens_after_three_failures(make) -> None:
    client, sdk = make(*[api_error(500)] * 3, reply([{"text": "never"}]), max_retries=0)
    for i in range(3):
        with pytest.raises(errors.ServerError):
            ask(client, f"q{i}")
    with pytest.raises(ProviderUnavailable):
        ask(client, "q3")
    assert len(sdk.calls) == 3


def test_success_resets_failure_count(make) -> None:
    client, _ = make(api_error(500), api_error(500), reply([{"text": "ok"}]), api_error(500),
                     reply([{"text": "ok"}]), max_retries=0)
    for i in range(2):
        with pytest.raises(errors.ServerError):
            ask(client, f"a{i}")
    ask(client, "b")
    with pytest.raises(errors.ServerError):
        ask(client, "c")
    assert ask(client, "d").text == "ok"


# ---------- request shape ----------

def test_tool_specs_become_one_declaration_each() -> None:
    specs = tool_specs()
    declarations = function_declarations(specs)
    assert [d.name for d in declarations] == [s["name"] for s in specs]
    assert all(isinstance(d, types.FunctionDeclaration) for d in declarations)
    by_name = {d.name: d for d in declarations}
    assert by_name["get_request"].parameters is None
    assert by_name["get_ad"].parameters.required == ["ad_id"]
    assert by_name["simulate_allocation"].parameters.properties["scope_priority"].nullable is True


def test_request_disables_automatic_function_calling(make) -> None:
    client, sdk = make(reply([{"text": '{"ok": false}'}]))
    ask(client, tools=tool_specs(), response_schema=SCHEMA)
    config = sdk.calls[0]["config"]
    assert config.automatic_function_calling.disable is True
    assert len(config.tools[0].function_declarations) == len(tool_specs())
    assert config.response_mime_type == "application/json"
    assert config.system_instruction == "system" and config.temperature == 0


def test_thought_parts_are_not_text(make) -> None:
    client, _ = make(reply([{"text": "thinking...", "thought": True}, {"text": "answer"}]))
    assert ask(client).text == "answer"


# ---------- secrets and config ----------

def test_api_key_never_written(make, tmp_path) -> None:
    client, _ = make(reply([{"text": "a"}]), api_error(400), api_error(429), reply([{"text": "b"}]))
    ask(client, "one")
    with pytest.raises(errors.APIError):
        ask(client, "two")
    ask(client, "three")
    ask(client, "one")  # cache hit
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    assert all(SECRET not in p.read_text(encoding="utf-8") for p in files)
    assert SECRET not in repr(client.config)


def test_config_from_env_and_env_file() -> None:
    parsed = parse_env_file("# comment\nGEMINI_API_KEY='k'\nexport LLM_RPM=3\nbad line\nLLM_OFFLINE=1\n")
    assert parsed == {"GEMINI_API_KEY": "k", "LLM_RPM": "3", "LLM_OFFLINE": "1"}
    config = Config.from_env({**parsed, "LLM_PROVIDER": "gemini"})
    assert (config.api_key, config.rpm, config.offline, config.agent_model) == ("k", 3, True, "gemini-3.7-flash")
    assert config.media_model == "gemini-3.5-flash-lite" and config.provider == "gemini"
    assert Config.from_env(parsed).agent_model == "claude-haiku-5-5"  # anthropic is the default provider
    defaults = Config.from_env({})
    assert defaults.api_key is None and defaults.budget_usd == 5 and defaults.cache_path.name == "llm_calls.jsonl"


def test_rate_limiter_waits_per_model() -> None:
    from agent.llm import RateLimiter
    now = [0.0]
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(2, clock=lambda: now[0], sleep=sleep)
    limiter.acquire("a"); limiter.acquire("a"); limiter.acquire("b")  # noqa: E702
    assert waits == []
    limiter.acquire("a")
    assert waits == [60.0] and now[0] == 60.0


# ---------- prices, cached billing and thinking ----------

def test_prices_file_has_verified_flash_rates() -> None:
    prices = load_prices()
    flash = prices["models"]["gemini-3.7-flash"]
    assert (flash["input_per_1m_usd"], flash["output_per_1m_usd"], flash["cached_input_per_1m_usd"]) == (0.75, 3.75, 0.075)
    assert flash["verified"] is True and flash["checked_on"] == "2026-12-13"
    assert flash["source"] == "Gemini API paid tier, introductory rate through 2026-12-31"
    assert prices["models"]["gemini-3.5-flash-lite"]["verified"] is False


def test_cached_input_billed_at_cached_rate() -> None:
    prices = load_prices()
    full = estimate_cost(prices, "gemini-3.7-flash", 1_000_000, 0)
    half_cached = estimate_cost(prices, "gemini-3.7-flash", 1_000_000, 0, cached_tokens=500_000)
    assert full == pytest.approx(0.75)
    assert half_cached == pytest.approx(0.5 * 0.75 + 0.5 * 0.075)
    assert estimate_cost(prices, "gemini-3.7-flash", 0, 1_000_000) == pytest.approx(3.75)
    assert estimate_cost(PRICES, "m", 100, 0, cached_tokens=100) == estimate_cost(PRICES, "m", 100, 0)  # no cached rate


def test_cached_tokens_read_from_usage_metadata_and_billed(make) -> None:
    prices = {"default": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 0.0, "cached_input_per_1m_usd": 0.1},
              "models": {}}
    client, _ = make(reply([{"text": "a"}], prompt=1_000_000, output=0, thoughts=0, cached=600_000))
    client.prices = prices
    response = ask(client)
    assert response.usage["cached_tokens"] == 600_000 and response.usage["input_tokens"] == 1_000_000
    assert receipts(client)[0]["cost_usd"] == pytest.approx(0.4 + 0.06)


def test_thinking_level_goes_to_thinking_config(make) -> None:
    client, sdk = make(reply([{"text": "a"}]), reply([{"text": "b"}]))
    ask(client, "one", thinking_level="low")
    ask(client, "two")
    assert sdk.calls[0]["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert sdk.calls[1]["config"].thinking_config is None


def test_thinking_level_changes_cache_key_only_when_set() -> None:
    args = ("m", "s", ["x"], None, None, 0, 10)
    assert cache_key(*args) == cache_key(*args, None)
    assert cache_key(*args, "low") != cache_key(*args) != cache_key(*args, "high")


def test_thinking_level_config() -> None:
    assert Config().agent_thinking_level == "low" and Config.from_env({}).agent_thinking_level == "low"
    assert Config.from_env({"AGENT_THINKING_LEVEL": "HIGH"}).agent_thinking_level == "high"
    assert Config.from_env({"AGENT_THINKING_LEVEL": "default"}).agent_thinking_level is None
    with pytest.raises(ValueError):
        Config.from_env({"AGENT_THINKING_LEVEL": "extreme"})


# ---------- circuit breaker: cool-down and half-open trial ----------

def test_circuit_half_open_after_cool_down(tmp_path) -> None:
    now = [0.0]
    config = Config(api_key=SECRET, rpm=0, max_retries=0, circuit_cooldown_s=60,
                    cache_path=tmp_path / "cache.jsonl")
    sdk = FakeSDK(*[api_error(500)] * 3, api_error(500), reply([{"text": "ok"}]), reply([{"text": "ok2"}]))
    client = GeminiClient(config, prices=PRICES, sdk_client=sdk, run_id="t", runs_dir=tmp_path / "runs",
                          sleep=lambda s: None, clock=lambda: now[0], rng=lambda: 0.5)
    for i in range(3):
        with pytest.raises(errors.ServerError):
            ask(client, f"q{i}")
    now[0] = 59.0
    with pytest.raises(ProviderUnavailable):  # still cooling down: no call made
        ask(client, "early")
    assert len(sdk.calls) == 3
    now[0] = 61.0
    with pytest.raises(errors.ServerError):  # the one trial call fails ...
        ask(client, "trial-1")
    with pytest.raises(ProviderUnavailable):  # ... so the circuit opens again for a new cool-down
        ask(client, "after-failed-trial")
    assert len(sdk.calls) == 4
    now[0] = 122.0
    assert ask(client, "trial-2").text == "ok"  # a successful trial closes the circuit
    assert client.ledger.consecutive_failures == 0 and client.ledger.trial_in_flight is False
    assert ask(client, "normal").text == "ok2"


def test_only_one_trial_call_while_half_open(tmp_path) -> None:
    now = [100.0]
    client = GeminiClient(Config(api_key=SECRET, rpm=0, cache_path=tmp_path / "c.jsonl"), prices=PRICES,
                          sdk_client=FakeSDK(), run_id="t", runs_dir=tmp_path / "runs", clock=lambda: now[0])
    client.ledger.consecutive_failures, client.ledger.opened_at = 3, 0.0
    assert client._reserve(0.0) is True  # first caller after the cool-down is the trial
    with pytest.raises(ProviderUnavailable):
        client._reserve(0.0)  # a second caller waits while the trial runs
