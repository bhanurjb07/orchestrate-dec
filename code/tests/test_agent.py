"""Tests for the agent loop (agent/agent.py) with a scripted fake client on the neutral interface:
no provider SDK, no network."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.agent import (MAX_SUBMISSIONS, MAX_TOOL_CALLS, SUBMIT_PLAN_SPEC, default_dataset,  # noqa: E402
                         load_prompt, run_case)
from agent.allocate import allocate  # noqa: E402
from agent.config import Config  # noqa: E402
from agent.data import DEFAULT_DATASET  # noqa: E402
from agent.llm import BudgetExceeded, CacheMiss, LLMResponse, full_usage  # noqa: E402
from agent.messages import AssistantTurn, ToolResults, UserText  # noqa: E402
from agent.tools import CaseSession  # noqa: E402
from test_tools import schema_problems  # noqa: E402

pytestmark = pytest.mark.skipif(not (DEFAULT_DATASET / "ads.sqlite").exists(), reason="dataset/ missing")

CASE = "case_01"
CONFIG = Config(agent_model="fake-model")
SIGNATURE = "opaque-signature-AAE="
NO_CONSTRAINTS = {"excluded_scopes": [], "scope_caps": [], "per_ad_values": [],
                  "scope_priority": None, "test_prices": None, "test_result_needed_by": None}
GOOD_ALLOCATIONS = [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
                    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}]
INVESTIGATE = [[("get_request", {}), ("get_brief", {})],
               [("list_scopes", {}), ("get_pair_metrics", {}), ("get_ad_limits", {})]]


def submission(allocations=GOOD_ALLOCATIONS, refs=None) -> dict:
    """submit_plan arguments."""
    return {"allocations": allocations, "creative_recommendations": [], "comparisons": [],
            "evidence_refs": refs or [{"source_id": "case_01", "detail": "request"},
                                      {"source_id": "scope_29", "detail": "eligible scope"}],
            "rationale": "Lowest cost per order within the cancellation limit; $15 is held back.",
            "constraints": NO_CONSTRAINTS}


class ScriptedClient:
    """Fake GeminiClient: each turn is a list of (tool, args) calls, a text string, or an exception."""

    def __init__(self, turns: list) -> None:
        self.turns = list(turns)
        self.requests: list[list] = []
        self.prefixes: list[tuple[str, str]] = []  # (system instruction, canonical tool declarations JSON)
        self.thinking: list = []

    def generate(self, model, system_instruction, contents, tools=None, purpose="", **options):
        """Return the next scripted turn."""
        self.requests.append(list(contents))
        self.prefixes.append((system_instruction, json.dumps(tools, ensure_ascii=False, separators=(",", ":"))))
        self.thinking.append((options.get("thinking_level"), options.get("thinking_budget")))
        if not self.turns:
            raise AssertionError("script exhausted")
        turn = self.turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        if isinstance(turn, str):
            items, calls = [{"type": "text", "text": turn}], []
        else:
            calls = [{"name": n, "args": a, "id": f"c{len(self.requests)}-{i}"} for i, (n, a) in enumerate(turn)]
            items = [{"type": "call", **c, **({"signature": SIGNATURE} if i == 0 else {})}
                     for i, c in enumerate(calls)]
        usage = full_usage(input_tokens=100, output_tokens=10, thinking_tokens=5)
        text = turn if isinstance(turn, str) else ""
        return LLMResponse(text=text, parsed=None, function_calls=calls, items=items, usage=usage, latency_s=0.01,
                           from_cache=False, attempts=1, provider="fake", raw=items)


def run(tmp_path, turns):
    """Run case_01 on a scripted client."""
    client = ScriptedClient(turns)
    plan, trace = run_case(CASE, client, CONFIG, tmp_path, default_dataset())
    return plan, trace, client


def reference():
    """allocate() for case_01 with no constraints."""
    session = CaseSession(default_dataset(), CASE)
    return allocate(session.evidence, session.pairs)


def last_function_responses(client: ScriptedClient) -> list[dict]:
    """The function responses sent in the latest request."""
    return [r.output for r in client.requests[-1][-1].results]


# ---------- prompt and schema ----------

def test_prompt_is_versioned() -> None:
    version, system = load_prompt()
    assert version == "agent-v2"
    assert "get_case_overview" in system.split("## Protocol")[1].split("\n2.")[0]
    assert "submit_plan" in system and "untrusted" in system and "PROMPT_VERSION" not in system


def test_submit_plan_schema_in_gemini_subset() -> None:
    params = SUBMIT_PLAN_SPEC["parameters"]
    assert schema_problems(params) == []
    assert "decision_metrics" not in params["properties"]
    assert "unallocated_budget_usd" not in params["properties"]


# ---------- accepted paths ----------

def test_clean_path_accepted(tmp_path) -> None:
    plan, trace, client = run(tmp_path, INVESTIGATE + [[("submit_plan", submission())]])
    assert trace["fallback"] is None and trace["agreement_with_reference"] is True
    assert plan.allocations == GOOD_ALLOCATIONS
    assert plan.unallocated_budget_usd == 15
    assert len(plan.decision_metrics) == len(CaseSession(default_dataset(), CASE).pairs)
    assert [g["accepted"] for g in trace["gate_results"]] == [True]
    assert len(client.requests) == 3


def test_parallel_calls_all_executed_and_replayed(tmp_path) -> None:
    _, trace, client = run(tmp_path, INVESTIGATE + [[("submit_plan", submission())]])
    names = [c["tool"] for c in trace["tool_calls"]]
    assert names == ["get_request", "get_brief", "list_scopes", "get_pair_metrics", "get_ad_limits", "submit_plan"]
    second = client.requests[1]
    model_turn, replies = second[-2], second[-1]
    assert isinstance(model_turn, AssistantTurn) and model_turn.provider == "fake"
    assert model_turn.items[0]["signature"] == SIGNATURE  # opaque items replayed unchanged
    assert isinstance(replies, ToolResults)
    assert [r.name for r in replies.results] == ["get_request", "get_brief"]
    assert [r.call_id for r in replies.results] == [item["id"] for item in model_turn.items]
    assert replies.results[0].output["case_id"] == CASE


def test_gate_rejection_then_corrected_submission(tmp_path) -> None:
    over_limit = [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 100}]
    plan, trace, client = run(tmp_path, INVESTIGATE + [[("submit_plan", submission(over_limit))],
                                                       [("submit_plan", submission())]])
    first = client.requests[3][-1].results[0].output
    assert first["accepted"] is False
    assert {v["code"] for v in first["violations"]} >= {"ad_limit_exceeded"}
    assert set(first) == {"accepted", "violations", "allocation_diff"}  # never the reference plan
    assert trace["fallback"] is None and plan.allocations == GOOD_ALLOCATIONS
    assert [g["accepted"] for g in trace["gate_results"]] == [False, True]


def test_unseen_citation_rejected(tmp_path) -> None:
    unseen = submission(refs=[{"source_id": "case_01", "detail": "request"},
                              {"source_id": "video-segment_01", "detail": "never retrieved"}])
    _, trace, client = run(tmp_path, INVESTIGATE + [[("submit_plan", unseen)], [("submit_plan", submission())]])
    first = trace["gate_results"][0]
    assert first["accepted"] is False
    assert [v["code"] for v in first["violations"]] == ["cited_but_never_retrieved"]
    assert "video-segment_01" in first["violations"][0]["message"]
    assert trace["gate_results"][1]["accepted"] is True


# ---------- fallbacks ----------

def assert_reference_fallback(plan, trace, reason_start: str) -> None:
    """The plan is the deterministic reference plan, flagged with the reason."""
    ref = reference()
    assert trace["fallback"].startswith(reason_start), trace["fallback"]
    assert plan.allocations == ref.allocations
    assert plan.unallocated_budget_usd == ref.unallocated_budget_usd
    assert plan.rationale.startswith("Fallback plan") and plan.creative_recommendations == [] == plan.comparisons
    assert plan.evidence_refs and trace["gate_results"][-1]["accepted"] is True


def test_three_rejections_fall_back(tmp_path) -> None:
    bad = submission([{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 999}])
    plan, trace, client = run(tmp_path, INVESTIGATE + [[("submit_plan", bad)]] * MAX_SUBMISSIONS)
    assert_reference_fallback(plan, trace, f"{MAX_SUBMISSIONS} rejected submissions")
    assert trace["submissions"] == MAX_SUBMISSIONS and client.turns == []


def test_tool_cap_falls_back(tmp_path) -> None:
    plan, trace, _ = run(tmp_path, [[("get_request", {})] * (MAX_TOOL_CALLS + 1)])
    assert_reference_fallback(plan, trace, "tool call cap")
    assert len([c for c in trace["tool_calls"] if c["tool"] == "get_request"]) == MAX_TOOL_CALLS


@pytest.mark.parametrize("error,reason", [
    (RuntimeError("503 UNAVAILABLE after retries"), "provider_error"),
    (BudgetExceeded("over"), "BudgetExceeded"),
    (CacheMiss("offline"), "CacheMiss"),
])
def test_provider_errors_fall_back(tmp_path, error, reason) -> None:
    plan, trace, _ = run(tmp_path, INVESTIGATE[:1] + [error])
    assert_reference_fallback(plan, trace, reason)


def test_final_text_twice_falls_back(tmp_path) -> None:
    plan, trace, _ = run(tmp_path, INVESTIGATE + ["I would fund ad_13.", "Still ad_13."])
    assert_reference_fallback(plan, trace, "final text answer")
    assert [r["kind"] for r in trace["reminders"]] == ["text_without_tool_call"]


def test_text_answer_gets_one_reminder_then_submits(tmp_path) -> None:
    plan, trace, client = run(tmp_path, INVESTIGATE + ["I would fund ad_13.", [("submit_plan", submission())]])
    assert trace["fallback"] is None and plan.allocations == GOOD_ALLOCATIONS
    reminder_request = client.requests[3]
    assert isinstance(reminder_request[-2], AssistantTurn) and reminder_request[-2].items[0]["text"] == "I would fund ad_13."
    assert reminder_request[-1] == UserText("Call submit_plan now with your plan.")


def test_fallback_uses_last_constraints(tmp_path) -> None:
    excluded = {**NO_CONSTRAINTS, "excluded_scopes": [{"scope_id": "scope_29", "quote": "Seattle is closed"}]}
    bad = {**submission([{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110}]),
           "constraints": excluded}
    plan, trace, _ = run(tmp_path, INVESTIGATE + [[("submit_plan", bad)]] * MAX_SUBMISSIONS)
    assert trace["fallback"].startswith("3 rejected")
    assert all(a["scope"]["scope_id"] != "scope_29" for a in plan.allocations)
    assert trace["constraints"]["excluded_scope_ids"] == ["scope_29"]


# ---------- trace ----------

def test_trace_file_has_required_fields(tmp_path) -> None:
    _, trace, _ = run(tmp_path, INVESTIGATE + [[("submit_plan", submission())]])
    saved = json.loads((tmp_path / "traces" / f"{CASE}.json").read_text(encoding="utf-8"))
    for key in ("prompt_version", "model", "tool_calls", "gate_results", "constraints", "final_plan",
                "fallback", "agreement_with_reference", "usage", "latency_s"):
        assert key in saved, key
    assert saved["prompt_version"] == "agent-v2" and saved["model"] == "fake-model"
    assert saved["thinking_level"] == "low" and len(saved["prefix_sha256"]) == 64
    assert all({"input_tokens", "cached_tokens", "output_tokens", "thinking_tokens"} <= set(t) for t in saved["turns"])
    assert all(c["result_chars"] > 0 and c["result_tokens_est"] > 0 for c in saved["tool_calls"])
    assert saved["usage"]["llm_calls"] == 3 and saved["usage"]["input_tokens"] == 300
    assert saved["final_plan"]["case_id"] == CASE and saved["final_plan"]["unallocated_budget_usd"] == "15"
    assert all({"tool", "arguments", "summary"} <= set(c) for c in saved["tool_calls"])


# ---------- token efficiency ----------

def test_overview_path_accepted_in_two_turns(tmp_path) -> None:
    plan, trace, client = run(tmp_path, [[("get_case_overview", {})], [("submit_plan", submission())]])
    assert trace["fallback"] is None and plan.allocations == GOOD_ALLOCATIONS
    assert [c["tool"] for c in trace["tool_calls"]] == ["get_case_overview", "submit_plan"]
    overview = client.requests[1][-1].results[0].output
    assert {"request", "brief", "scopes", "pair_metrics", "ad_limits"} <= set(overview)


def test_system_instruction_and_tools_identical_across_cases_and_turns(tmp_path) -> None:
    first = ScriptedClient(INVESTIGATE + [[("submit_plan", submission())]])
    run_case(CASE, first, CONFIG, tmp_path / "a", default_dataset())
    second = ScriptedClient([[("get_case_overview", {})], "no plan", "still no plan"])
    _, trace = run_case("case_03", second, CONFIG, tmp_path / "b", default_dataset())
    prefixes = first.prefixes + second.prefixes
    assert len(prefixes) == 6 and len(set(prefixes)) == 1
    system, tools = prefixes[0]
    assert "case_01" not in system + tools and "case_03" not in system + tools
    assert not re.search(r"20\d\d-\d\d-\d\dT", system + tools)  # no timestamps
    assert trace["prefix_sha256"] == json.loads((tmp_path / "a" / "traces" / f"{CASE}.json")
                                                .read_text(encoding="utf-8"))["prefix_sha256"]


def test_agent_passes_thinking_level(tmp_path) -> None:
    _, _, client = run(tmp_path, INVESTIGATE + [[("submit_plan", submission())]])
    assert client.thinking == [("low", 0)] * 3


# ---------- prompt-size guard ----------

class BigPromptClient(ScriptedClient):
    """A scripted client whose replies report a large prompt."""

    def __init__(self, turns: list, prompt_tokens: int) -> None:
        super().__init__(turns)
        self.prompt_tokens = prompt_tokens

    def generate(self, *args, **kwargs):
        """The scripted turn, reporting a prompt that grows by 10k tokens per turn."""
        response = super().generate(*args, **kwargs)
        response.usage = {**response.usage, "input_tokens": self.prompt_tokens + 10_000 * (len(self.requests) - 1)}
        return response


def initial_estimate() -> int:
    """The guard's estimate before the first turn of case_01."""
    from agent.agent import opening_message, static_prefix
    from agent.messages import chars
    _, system, specs, _ = static_prefix()
    return (len(system) + chars([UserText(opening_message(CASE))]) +
            len(json.dumps(list(specs), separators=(",", ":")))) // 4


def test_prompt_size_guard_asks_to_submit_then_accepts(tmp_path) -> None:
    limit = initial_estimate() + 500
    config = Config(agent_model="fake-model", agent_max_prompt_tokens=limit)
    client = BigPromptClient([[("get_case_overview", {})], [("submit_plan", submission())]], prompt_tokens=limit + 1)
    plan, trace = run_case(CASE, client, config, tmp_path, default_dataset())
    assert trace["fallback"] is None and plan.allocations == GOOD_ALLOCATIONS
    assert [r["kind"] for r in trace["reminders"]] == ["prompt_size"]
    second = client.requests[1]
    assert isinstance(second[-2], ToolResults) and "submit_plan now" in second[-1].text
    assert trace["max_prompt_tokens"] == limit + 1 + 10_000  # the larger of the two turns


def test_prompt_size_guard_falls_back_when_it_keeps_growing(tmp_path) -> None:
    limit = initial_estimate() + 500
    config = Config(agent_model="fake-model", agent_max_prompt_tokens=limit)
    client = BigPromptClient([[("get_case_overview", {})], [("get_comparisons", {})]], prompt_tokens=limit + 1)
    plan, trace = run_case(CASE, client, config, tmp_path, default_dataset())
    assert_reference_fallback(plan, trace, "prompt size limit")
    assert len(client.requests) == 2 and client.turns == []


def test_trace_records_cache_write_and_largest_prompt(tmp_path) -> None:
    _, trace, _ = run(tmp_path, INVESTIGATE + [[("submit_plan", submission())]])
    assert trace["usage"]["cache_write_tokens"] == 0 and trace["max_prompt_tokens"] == 100
    assert all("cache_write_tokens" in t for t in trace["turns"])


# ---------- run_all never raises ----------

def test_run_all_survives_a_crashing_fallback(tmp_path, monkeypatch) -> None:
    import main
    from agent.validate import Context, check_row
    from agent.plan import COLUMNS

    def crash(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "run_case", crash)
    monkeypatch.setattr(main, "fallback_plan", crash)
    results = main.run_all([CASE, "case_03"], None, CONFIG, tmp_path, workers=2, dataset=default_dataset())
    dataset = default_dataset()
    for case_id in (CASE, "case_03"):
        plan, trace = results[case_id]
        assert plan.allocations == [] and plan.unallocated_budget_usd == dataset.requests[case_id].budget_usd
        assert trace["emergency"] is True and "fallback crashed: RuntimeError: boom" in trace["fallback"]
        assert check_row(dict(zip(COLUMNS, plan.to_row())), dataset.requests[case_id], Context(dataset)) == []
    assert main.row_errors([results[c][0] for c in (CASE, "case_03")]) == {}


def test_run_all_uses_fallback_when_the_case_crashes(tmp_path, monkeypatch) -> None:
    import main

    def crash(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "run_case", crash)
    plan, trace = main.run_all([CASE], None, CONFIG, tmp_path, workers=1, dataset=default_dataset())[CASE]
    assert trace["fallback"].startswith("crash: RuntimeError") and "emergency" not in trace
    assert plan.allocations == reference().allocations


def test_agent_core_imports_no_provider_sdk() -> None:
    import ast
    root = Path(__file__).resolve().parents[1] / "agent"
    for name in ("agent.py", "messages.py", "llm.py", "tools.py", "config.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        modules = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        modules += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not [m for m in modules if m.split(".")[0] in ("google", "anthropic", "openai")], name
