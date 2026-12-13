"""Tests for the Anthropic provider (agent/providers/anthropic_provider.py) with a fake SDK: no network."""

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import anthropic
import httpx2
import pytest
from anthropic.types import Message

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.agent import static_prefix, opening_message  # noqa: E402
from agent.config import Config  # noqa: E402
from agent.llm import estimate_cost, load_prices, usage_summary  # noqa: E402
from agent.messages import ToolResult, ToolResults, UserText  # noqa: E402
from agent.providers import make_client  # noqa: E402
from agent.providers.anthropic_provider import AnthropicClient, json_schema, thinking_param  # noqa: E402
from agent.tools import tool_specs  # noqa: E402

SECRET = "fake-anthropic-test-key-0123456789"
MODEL = "claude-haiku-5-5"
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
THINKING = {"type": "thinking", "thinking": "", "signature": "EqQBCkgIARABGAIiQ-opaque-signature=="}


def message(content: list[dict], input_tokens: int = 50, read: int = 0, write: int = 0, output: int = 20,
            thinking: int = 0, stop: str = "tool_use") -> Message:
    """A fake Messages API reply."""
    usage = {"input_tokens": input_tokens, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
             "output_tokens": output, "output_tokens_details": {"thinking_tokens": thinking}}
    return Message.model_validate({"id": "msg_test", "type": "message", "role": "assistant", "model": MODEL,
                                   "content": content, "stop_reason": stop, "stop_sequence": None, "usage": usage})


def tool_use(call_id: str, name: str, args: dict | None = None) -> dict:
    """A tool_use content block."""
    return {"type": "tool_use", "id": call_id, "name": name, "input": args or {}}


def status_error(code: int, retry_after: str | None = None) -> anthropic.APIStatusError:
    """An SDK status error as the SDK would raise it."""
    headers = {"retry-after": retry_after} if retry_after else {}
    response = httpx2.Response(code, request=REQUEST, headers=headers)
    cls = {400: anthropic.BadRequestError, 401: anthropic.AuthenticationError, 403: anthropic.PermissionDeniedError,
           429: anthropic.RateLimitError, 500: anthropic.InternalServerError,
           529: anthropic.OverloadedError}[code]
    return cls(f"fake {code}", response=response, body=None)


class FakeSDK:
    """Stands in for anthropic.Anthropic: messages.create returns or raises scripted results."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        """Record a deep copy of the request and pop the next result."""
        self.calls.append(copy.deepcopy(kwargs))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
def make(tmp_path):
    """Build an Anthropic client on a fake SDK with temp cache and runs dirs."""
    sleeps: list[float] = []

    def build(*results, **overrides):
        config = replace(Config(anthropic_api_key=SECRET, rpm=0, cache_path=tmp_path / "cache" / "llm.jsonl"),
                         **overrides)
        sdk = FakeSDK(*results)
        client = AnthropicClient(config, sdk_client=sdk, run_id="t", runs_dir=tmp_path / "runs",
                                 sleep=sleeps.append, rng=lambda: 0.5)
        return client, sdk

    build.sleeps = sleeps
    return build


def ask(client, conversation=None, **kw):
    """One generate call with fixed arguments and the real tool specs."""
    return client.generate(MODEL, "system prompt", conversation or [UserText("hi")], tools=tool_specs(),
                           purpose="test", **kw)


# ---------- tool use, replay and pairing ----------

def test_tool_results_paired_by_id_in_one_user_message(make) -> None:
    first_reply = message([THINKING, tool_use("toolu_1", "get_request"), tool_use("toolu_2", "list_scopes")])
    client, sdk = make(first_reply, message([{"type": "text", "text": "done"}], stop="end_turn"))
    first = ask(client)
    assert [c["id"] for c in first.function_calls] == ["toolu_1", "toolu_2"]
    conversation = [UserText("hi"), first.turn,
                    ToolResults((ToolResult("toolu_1", "get_request", {"a": 1}),
                                 ToolResult("toolu_2", "list_scopes", {"error": "x"})))]
    ask(client, conversation)
    messages = sdk.calls[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    results = messages[2]["content"]
    assert [b["type"] for b in results] == ["tool_result", "tool_result"]
    assert [b["tool_use_id"] for b in results] == ["toolu_1", "toolu_2"]
    assert json.loads(results[0]["content"]) == {"a": 1} and results[1]["is_error"] is True
    assert messages[1]["content"][0] == THINKING  # thinking block and signature replayed unchanged


def test_reminder_text_goes_after_tool_results_in_the_same_message(make) -> None:
    client, sdk = make(message([tool_use("toolu_1", "get_request")]), message([{"type": "text", "text": "ok"}]))
    first = ask(client)
    ask(client, [UserText("hi"), first.turn, ToolResults((ToolResult("toolu_1", "get_request", {}),)),
                 UserText("Call submit_plan now with your plan.")])
    last = sdk.calls[1]["messages"][-1]
    assert [b["type"] for b in last["content"]] == ["tool_result", "text"]


def test_assistant_blocks_replay_through_the_cache(make, tmp_path) -> None:
    client, _ = make(message([THINKING, {"type": "text", "text": "Reading."}, tool_use("toolu_9", "get_request")]))
    live = ask(client, thinking_budget=2048)
    reloaded, sdk = make()  # same cache file, no scripted replies
    cached = ask(reloaded, thinking_budget=2048)
    assert cached.from_cache and sdk.calls == []
    assert cached.items == live.items and cached.turn == live.turn
    assert cached.items[0] == THINKING and cached.function_calls == live.function_calls
    replayer, sdk2 = make(message([{"type": "text", "text": "next"}], stop="end_turn"))
    ask(replayer, [UserText("hi"), cached.turn, ToolResults((ToolResult("toolu_9", "get_request", {}),))],
        thinking_budget=2048)
    assert sdk2.calls[0]["messages"][1]["content"] == [THINKING, {"type": "text", "text": "Reading."},
                                                       tool_use("toolu_9", "get_request")]


def test_agent_loop_end_to_end_with_anthropic(make, tmp_path) -> None:
    from agent.agent import default_dataset, run_case
    submit = {"allocations": [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
                              {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}],
              "creative_recommendations": [], "comparisons": [],
              "evidence_refs": [{"source_id": "case_01", "detail": "request"}],
              "rationale": "Lowest cost per order within the limit.",
              "constraints": {"excluded_scopes": [], "scope_caps": [], "per_ad_values": [], "scope_priority": None,
                              "test_prices": None, "test_result_needed_by": None}}
    client, sdk = make(message([tool_use("toolu_a", "get_case_overview"), tool_use("toolu_b", "get_comparisons")]),
                       message([tool_use("toolu_c", "submit_plan", submit)]))
    config = replace(client.config, agent_model=MODEL)
    plan, trace = run_case("case_01", client, config, tmp_path / "run", default_dataset())
    assert trace["fallback"] is None and trace["provider"] == "anthropic"
    second = sdk.calls[1]["messages"]
    assert [b["tool_use_id"] for b in second[2]["content"]] == ["toolu_a", "toolu_b"]
    assert second[0]["content"][0]["text"] == opening_message("case_01")


# ---------- caching ----------

def test_cache_control_on_tools_system_and_latest_turn(make) -> None:
    client, sdk = make(message([tool_use("toolu_1", "get_request")]), message([{"type": "text", "text": "x"}]))
    first = ask(client)
    conversation = [UserText("hi"), first.turn, ToolResults((ToolResult("toolu_1", "get_request", {}),))]
    ask(client, conversation)
    request = sdk.calls[1]
    marked_tools = [t["name"] for t in request["tools"] if "cache_control" in t]
    assert marked_tools == [request["tools"][-1]["name"]]
    assert request["system"] == [{"type": "text", "text": "system prompt", "cache_control": {"type": "ephemeral"}}]
    assert request["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    earlier = [b for m in request["messages"][:-1] for b in m["content"]]
    assert all("cache_control" not in b for b in earlier)
    assert all("cache_control" not in b for b in first.turn.items)  # never stored in the conversation
    breakpoints = json.dumps(request).count('"cache_control"')
    assert breakpoints == 3


def test_system_and_tools_identical_across_cases() -> None:
    client = AnthropicClient(Config(rpm=0), sdk_client=object(), run_id="t")
    _, system, specs, _ = static_prefix()
    one = client.build_request(MODEL, system, [UserText(opening_message("case_01"))], list(specs), None, 8192, {})
    two = client.build_request(MODEL, system, [UserText(opening_message("case_03"))], list(specs), None, 8192, {})
    assert json.dumps(one["tools"]) == json.dumps(two["tools"]) and one["system"] == two["system"]
    assert "case_0" not in json.dumps([one["tools"], one["system"]])
    assert "temperature" not in one  # API version 2026-10-21 rejects sampling parameters


def test_nullable_becomes_a_type_union() -> None:
    specs = {s["name"]: s for s in tool_specs()}
    schema = json_schema(specs["estimate_test_cost"]["parameters"])
    assert schema["properties"]["result_needed_by"]["type"] == ["string", "null"]
    assert "nullable" not in json.dumps(schema)


# ---------- usage and prices ----------

def test_usage_parsing_with_cache_read_write_and_thinking(make) -> None:
    client, _ = make(message([{"type": "text", "text": "x"}], input_tokens=50, read=4000, write=1000, output=300,
                             thinking=100, stop="end_turn"))
    usage = ask(client).usage
    assert usage == {"input_tokens": 5050, "cached_tokens": 4000, "cache_write_tokens": 1000,
                     "output_tokens": 200, "thinking_tokens": 100}
    expected = (50 * 0.10 + 4000 * 0.01 + 1000 * 0.125 + 300 * 0.50) / 1e6
    receipt = json.loads((client.run_dir / "usage.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert receipt["cost_usd"] == pytest.approx(expected, abs=1e-6)
    assert receipt["provider"] == "anthropic"
    total = usage_summary(client.run_dir)["total"]
    assert (total["cached_tokens"], total["cache_write_tokens"]) == (4000, 1000)


def test_tiered_price_over_100k_prompt() -> None:
    prices = load_prices()
    assert estimate_cost(prices, MODEL, 100_000, 0) == pytest.approx(0.01)
    assert estimate_cost(prices, MODEL, 100_001, 0) == pytest.approx(100_001 * 0.50 / 1e6)
    assert estimate_cost(prices, MODEL, 200_000, 1_000_000, cached_tokens=150_000, cache_write_tokens=10_000) == \
        pytest.approx((40_000 * 0.50 + 150_000 * 0.05 + 10_000 * 0.625 + 1_000_000 * 2.50) / 1e6)
    sonnet = prices["models"]["claude-sonnet-5-5"]
    assert (sonnet["input_per_1m_usd"], sonnet["output_per_1m_usd"], sonnet["cached_input_per_1m_usd"],
            sonnet["cache_write_per_1m_usd"]) == (2.0, 10.0, 0.2, 2.5)
    assert prices["models"][MODEL]["source"] == "Anthropic pricing page"
    assert prices["models"][MODEL]["checked_on"] == "2026-12-13"


# ---------- retries ----------

@pytest.mark.parametrize("code", [400, 401, 403])
def test_client_errors_do_not_retry(make, code) -> None:
    client, sdk = make(status_error(code), message([{"type": "text", "text": "never"}]))
    with pytest.raises(anthropic.APIStatusError):
        ask(client)
    assert len(sdk.calls) == 1 and make.sleeps == [] and client.ledger.consecutive_failures == 0


@pytest.mark.parametrize("error", [status_error(429, "7"), status_error(500), status_error(529, "7"),
                                   anthropic.APIConnectionError(request=REQUEST),
                                   anthropic.APITimeoutError(request=REQUEST)])
def test_retryable_errors_retry_and_honour_retry_after(make, error) -> None:
    client, sdk = make(error, message([{"type": "text", "text": "ok"}], stop="end_turn"))
    response = ask(client)
    assert response.attempts == 2 and len(sdk.calls) == 2
    assert make.sleeps == [7.0 if isinstance(error, anthropic.APIStatusError) and
                           error.response.headers.get("retry-after") else 1.0]


# ---------- thinking and structured output ----------

def test_thinking_parameter() -> None:
    assert thinking_param(MODEL, 0, 8192) == ({"type": "disabled"}, 8192)
    assert thinking_param(MODEL, 4000, 8192) == ({"type": "adaptive"}, 8192)  # haiku-5-5: adaptive only
    assert thinking_param("claude-haiku-4-5", 4000, 8192) == ({"type": "enabled", "budget_tokens": 4000}, 12192)
    assert thinking_param("claude-sonnet-5-5", 0, 8192) == ({"type": "between_tools"}, 8192)
    assert thinking_param("claude-opus-5-5", 0, 8192) == (None, 8192)


def test_default_request_turns_thinking_off(make) -> None:
    client, sdk = make(message([{"type": "text", "text": "x"}], stop="end_turn"))
    ask(client)
    assert sdk.calls[0]["thinking"] == {"type": "disabled"} and "output_config" not in sdk.calls[0]


def test_structured_output_uses_output_config(make) -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    client, sdk = make(message([{"type": "text", "text": '{"ok": true}'}], stop="end_turn"))
    reply = client.generate(MODEL, "Reply with JSON.", ["Return ok."], response_schema=schema, purpose="t")
    assert reply.parsed == {"ok": True}
    assert sdk.calls[0]["output_config"] == {"format": {"type": "json_schema", "schema": {
        "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
        "additionalProperties": False}}}


# ---------- factory and secrets ----------

def test_make_client_picks_the_configured_provider(tmp_path) -> None:
    from agent.providers.gemini import GeminiClient
    config = Config(cache_path=tmp_path / "c.jsonl")
    assert isinstance(make_client(config, run_id="x", runs_dir=tmp_path), AnthropicClient)
    assert isinstance(make_client(replace(config, provider="gemini"), run_id="x", runs_dir=tmp_path), GeminiClient)
    with pytest.raises(ValueError):
        make_client(replace(config, provider="other"))
    with pytest.raises(ValueError):
        Config.from_env({"LLM_PROVIDER": "other"})


def test_api_keys_never_written(make, tmp_path) -> None:
    from agent.agent import default_dataset, run_case
    client, _ = make(message([{"type": "text", "text": "a"}], stop="end_turn"), status_error(400),
                     status_error(429), message([{"type": "text", "text": "b"}], stop="end_turn"),
                     message([{"type": "text", "text": "c"}], stop="end_turn"),
                     message([{"type": "text", "text": "d"}], stop="end_turn"),
                     api_key="AIza-GEMINI-SECRET-0123")
    ask(client, ["one"])
    with pytest.raises(anthropic.BadRequestError):
        ask(client, ["two"])
    ask(client, ["three"])
    ask(client, ["one"])  # cache hit
    run_case("case_01", client, replace(client.config, agent_model=MODEL), tmp_path / "run", default_dataset())
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert SECRET not in text and "AIza-GEMINI-SECRET-0123" not in text
    assert SECRET not in repr(client.config) and "AIza-GEMINI" not in repr(client.config)
