"""The agent loop: an LLM investigates one case with the read-only tools and submits a plan.

Provider-neutral: the conversation uses agent/messages.py and the client is any agent/llm.py
LLMClient (Anthropic or Gemini); no provider SDK is imported here.

Code owns the numbers: decision metrics come from metrics.py and unallocated budget is computed.
A plan is accepted only when the gate passes and every cited ID was returned by a tool. Anything
that stops the loop early falls back to the deterministic reference plan.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from agent.allocate import allocate
from agent.config import CODE_DIR, Config
from agent.constraints import CONSTRAINTS_JSON_SCHEMA, Constraints
from agent.data import Dataset
from agent.gate import GateResult, Violation, check_plan
from agent.llm import BudgetExceeded, CacheMiss, ProviderUnavailable
from agent.messages import ToolResult, ToolResults, UserText, chars
from agent.metrics import PairMetrics, pair_metrics
from agent.plan import COLUMNS, PLAN_JSON_SCHEMA, Plan, decision_metrics_from, money
from agent.tools import CaseSession, payload_size, tool_specs, to_jsonable

PROMPT_FILE = CODE_DIR / "prompts" / "agent_system.md"
MAX_TOOL_CALLS = 20
MAX_SUBMISSIONS = 3
MAX_TEXT_REMINDERS = 1
STOP_ERRORS = (BudgetExceeded, ProviderUnavailable, CacheMiss)
TEXT_REMINDER = "Call submit_plan now with your plan."
SIZE_REMINDER = ("This conversation is close to its size limit. Do not call more investigation tools. "
                 "Call submit_plan now with your plan.")

_PLAN = PLAN_JSON_SCHEMA["properties"]
SUBMIT_PLAN_SPEC: dict = {
    "name": "submit_plan",
    "description": (
        "Submit the final plan. Send the funded allocations, creative recommendations, comparisons "
        "(analyzed and proposed), evidence references, the rationale and the constraints you used. "
        "Code adds decision metrics and unallocated budget, then checks the plan. The reply says "
        "accepted, or lists violations to fix and allocation differences to explain."),
    "parameters": {
        "type": "object",
        "properties": {
            "allocations": _PLAN["allocations"],
            "creative_recommendations": _PLAN["creative_recommendations"],
            "comparisons": _PLAN["comparisons"],
            "evidence_refs": _PLAN["evidence_refs"],
            "rationale": {"type": "string", "description": "2 to 4 sentences: goal, budget split, secondary limit."},
            "constraints": CONSTRAINTS_JSON_SCHEMA,
        },
        "required": ["allocations", "creative_recommendations", "comparisons", "evidence_refs",
                     "rationale", "constraints"],
    },
}


# ---------- prompt and shared data ----------

def load_prompt(path: Path = PROMPT_FILE) -> tuple[str, str]:
    """(version, system instruction) from the prompt file's PROMPT_VERSION line."""
    text = path.read_text(encoding="utf-8")
    first, _, rest = text.partition("\n")
    match = re.fullmatch(r'PROMPT_VERSION = "([^"]+)"', first.strip())
    if not match:
        raise ValueError(f"{path} must start with PROMPT_VERSION = \"...\"")
    return match.group(1), rest.strip()


@lru_cache(maxsize=1)
def static_prefix() -> tuple[str, str, tuple[dict, ...], str]:
    """(prompt version, system instruction, tool specs, sha256 of both), built once per process.

    The system instruction and tool declarations are the request prefix Gemini's implicit cache can
    reuse, so they must be byte-identical for every case and turn: no case IDs, dates or timestamps
    go in them (the case ID is in the first user message, after the prefix). The specs are frozen as
    canonical JSON and parsed back so no caller can change their content or key order.
    """
    version, system = load_prompt()
    frozen = json.dumps(tool_specs() + [SUBMIT_PLAN_SPEC], ensure_ascii=False, separators=(",", ":"))
    specs = tuple(json.loads(frozen))
    digest = hashlib.sha256((system + "\n" + frozen).encode("utf-8")).hexdigest()
    return version, system, specs, digest


@lru_cache(maxsize=1)
def default_dataset() -> Dataset:
    """The dataset, loaded once per process."""
    return Dataset()


# ---------- plan assembly ----------

def pairs_for(session: CaseSession, constraints: Constraints) -> list[PairMetrics]:
    """Pair metrics, recomputed when the constraints give per-ad values in effect by as_of."""
    values = constraints.value_per_outcome(session.evidence.request.as_of)
    return pair_metrics(session.evidence, values) if values else session.pairs


def build_plan(session: CaseSession, args: dict, pairs: list[PairMetrics]) -> Plan:
    """A full Plan from submit_plan arguments; code fills metrics and the unallocated remainder."""
    allocations = [dict(a) for a in args.get("allocations") or []]
    spent = sum(a.get("allocation_usd") or 0 for a in allocations if isinstance(a.get("allocation_usd"), (int, float)))
    return Plan(
        case_id=session.case_id,
        allocations=allocations,
        unallocated_budget_usd=money(round(session.evidence.request.budget_usd - spent, 2)),
        decision_metrics=decision_metrics_from(pairs),
        creative_recommendations=[dict(c) for c in args.get("creative_recommendations") or []],
        comparisons=[dict(c) for c in args.get("comparisons") or []],
        evidence_refs=[dict(r) for r in args.get("evidence_refs") or []],
        rationale=str(args.get("rationale") or "").strip(),
    )


def citation_violations(plan: Plan, seen: set[str]) -> list[Violation]:
    """Cited IDs that no tool returned in this session."""
    cited = [(r.get("source_id"), "evidence_refs") for r in plan.evidence_refs]
    cited += [(c.get("source_id"), "creative_recommendations") for c in plan.creative_recommendations
              if c.get("source_id")]
    for c in plan.comparisons:
        if c.get("status") == "analyzed":
            cited += [(c.get("comparison_id"), "comparisons")] + [(arm, "comparisons") for arm in c.get("arms") or []]
    return [Violation("cited_but_never_retrieved", f"{where}: {source!r} was not returned by any tool")
            for source, where in cited if source not in seen]


def gate_report(gate: GateResult, extra: list[Violation]) -> dict:
    """What the model sees after a submission: violations and diffs only."""
    violations = [*gate.violations, *extra]
    return {"accepted": not violations,
            "violations": [to_jsonable(v) for v in violations],
            "allocation_diff": [to_jsonable(d) for d in gate.diff]}


def fallback_plan(session: CaseSession, constraints: Constraints, reason: str) -> tuple[Plan, Constraints, GateResult]:
    """The deterministic reference plan; retried with empty constraints if the gate rejects it."""
    for attempt in (constraints, Constraints()):
        pairs = pairs_for(session, attempt)
        reference = allocate(session.evidence, pairs, attempt)
        plan = Plan(case_id=session.case_id, allocations=reference.allocations,
                    unallocated_budget_usd=money(round(reference.unallocated_budget_usd, 2)),
                    decision_metrics=decision_metrics_from(pairs),
                    evidence_refs=_fallback_refs(session, pairs, reference.allocations),
                    rationale=_fallback_rationale(session, reference.allocations,
                                                  reference.unallocated_budget_usd, reason))
        gate = check_plan(plan, session.evidence, pairs, attempt)
        if gate.accepted:
            break
    return plan, attempt, gate


def _fallback_refs(session: CaseSession, pairs: list[PairMetrics], allocations: list[dict]) -> list[dict]:
    """The request plus the reports behind every funded pair."""
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    refs = [{"source_id": session.case_id, "detail": "request: budget, objective and secondary limit"}]
    for p in pairs:
        if (p.ad_id, p.scope_id) in funded:
            for source in dict.fromkeys(p.primary.source_ids + p.secondary.source_ids):
                refs.append({"source_id": source, "detail": f"metric evidence for {p.ad_id} in {p.scope_id}"})
    return refs


def _fallback_rationale(session: CaseSession, allocations: list[dict], unallocated: float, reason: str) -> str:
    """A plain statement that this is the fallback, with goal, budget and limit."""
    r = session.evidence.request
    return (f"Fallback plan ({reason}): the agent did not finish, so the deterministic reference allocation is used. "
            f"It funds {len(allocations)} pair(s) ranked by {r.objective}, only where the primary is confirmed and "
            f"{r.secondary_metric} {r.secondary_operator} {r.secondary_limit_pct}% is met; "
            f"${money(round(unallocated, 2))} of ${money(r.budget_usd)} stays unallocated.")


# ---------- the loop ----------

def opening_message(case_id: str) -> str:
    """The first user message; the only per-case text, placed after the cached prefix."""
    return f"Case {case_id}. Investigate it with the tools, following the protocol, and finish with submit_plan."


TIME_BUDGET = "time_budget"


def run_case(case_id: str, client: Any, config: Config, run_dir: Path,
             dataset: Dataset | None = None, deadline: float | None = None) -> tuple[Plan, dict]:
    """Investigate one case with the LLM and return (plan, trace); never raises on LLM failure.
    deadline is a time.monotonic() value: no model turn starts after it, and the case falls back with
    reason "time_budget"."""
    started = time.monotonic()
    session = CaseSession(dataset or default_dataset(), case_id)
    session.media_model = config.media_model  # read descriptions made by the configured media model
    version, system, frozen_specs, prefix_sha256 = static_prefix()
    specs = list(frozen_specs)
    conversation: list = [UserText(opening_message(case_id))]
    trace: dict = {"case_id": case_id, "prompt_version": version, "provider": getattr(client, "name", None),
                   "model": config.agent_model, "thinking_level": config.agent_thinking_level,
                   "thinking_budget": config.agent_thinking_budget, "prefix_sha256": prefix_sha256,
                   "turns": [], "tool_calls": [], "gate_results": [], "constraints": None, "fallback": None,
                   "reminders": [], "max_prompt_tokens": 0,
                   "usage": {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cached_tokens": 0,
                             "cache_write_tokens": 0, "llm_calls": 0, "cached_calls": 0}}
    last_constraints, tool_calls, submissions, text_answers = Constraints(), 0, 0, 0
    accepted: tuple[Plan, Constraints, GateResult] | None = None
    reason: str | None = None
    # prompt-size guard: the last real prompt size plus what was appended since (chars / 4)
    known_tokens = (len(system) + chars(conversation) + len(json.dumps(specs, separators=(",", ":")))) // 4
    known_mark = len(conversation)
    size_warning_at: int | None = None

    while accepted is None and reason is None:
        if deadline is not None and time.monotonic() >= deadline:
            reason = TIME_BUDGET
            break
        estimate = known_tokens + chars(conversation[known_mark:]) // 4
        if estimate > config.agent_max_prompt_tokens:
            if size_warning_at is None:
                conversation.append(UserText(SIZE_REMINDER))
                estimate += len(SIZE_REMINDER) // 4
                size_warning_at = estimate
                trace["reminders"].append({"kind": "prompt_size", "estimated_prompt_tokens": estimate})
            elif estimate > size_warning_at:
                reason = (f"prompt size limit: ~{estimate} estimated tokens > AGENT_MAX_PROMPT_TOKENS "
                          f"{config.agent_max_prompt_tokens} after a submit-now reminder")
                break
        try:
            response = client.generate(config.agent_model, system, conversation, tools=specs,
                                       purpose=f"{case_id}:turn{len(trace['turns']) + 1}",
                                       thinking_level=config.agent_thinking_level,
                                       thinking_budget=config.agent_thinking_budget)
        except STOP_ERRORS as err:
            reason = f"{type(err).__name__}: {err}"
            break
        except Exception as err:  # provider errors that survived retries
            reason = f"provider_error: {type(err).__name__}: {err}"
            break
        _record_usage(trace, response)
        conversation.append(response.turn)  # replayed as received (thought signatures, thinking blocks)
        known_tokens = sum(response.usage.get(k, 0) for k in ("input_tokens", "output_tokens", "thinking_tokens")) \
            or estimate + chars(conversation[-1:]) // 4
        known_mark = len(conversation)
        if not response.function_calls:
            text_answers += 1
            if text_answers > MAX_TEXT_REMINDERS:
                reason = "final text answer without submit_plan (after a reminder)"
                break
            conversation.append(UserText(TEXT_REMINDER))
            trace["reminders"].append({"kind": "text_without_tool_call", "turn": len(trace["turns"])})
            continue
        results: list[ToolResult] = []
        for call in response.function_calls:
            name, args = call["name"], call.get("args") or {}
            if name == "submit_plan":
                submissions += 1
                result, outcome = _submit(session, args, trace, submissions)
                if outcome is not None:
                    last_constraints = outcome[1]
                    if result["accepted"]:
                        accepted = outcome
                        break
                if submissions >= MAX_SUBMISSIONS:
                    reason = f"{MAX_SUBMISSIONS} rejected submissions"
                    break
            else:
                tool_calls += 1
                if tool_calls > MAX_TOOL_CALLS:
                    reason = f"tool call cap ({MAX_TOOL_CALLS}) reached"
                    break
                result = session.call(name, args)
                trace["tool_calls"].append(session.calls[-1])
            results.append(ToolResult(call.get("id"), name, result))
        else:
            # every function call of the turn is answered, in order, in one message
            conversation.append(ToolResults(tuple(results)))

    if accepted is not None:
        plan, constraints, gate = accepted
    else:
        plan, constraints, gate = fallback_plan(session, last_constraints, reason or "unknown")
        trace["fallback"] = reason
        trace["gate_results"].append({"submission": "fallback", **gate_report(gate, [])})
    trace.update(constraints=to_jsonable(constraints), final_plan=dict(zip(COLUMNS, plan.to_row())),
                 agreement_with_reference=not gate.diff, tool_call_count=tool_calls,
                 submissions=submissions, latency_s=round(time.monotonic() - started, 3))
    _write_trace(run_dir, case_id, trace)
    return plan, trace


def emergency_plan(dataset: Dataset, case_id: str, reason: str) -> Plan:
    """A valid plan with no allocations, for when even the fallback crashed: the whole budget stays
    unallocated, decision metrics come from metrics.py when they can be computed, and the reason is
    in the rationale."""
    request = dataset.requests[case_id]
    try:
        metrics = decision_metrics_from(pair_metrics(dataset.case_evidence(case_id)))
    except Exception:
        metrics = []
    return Plan(case_id=case_id, allocations=[], unallocated_budget_usd=money(request.budget_usd),
                decision_metrics=metrics,
                evidence_refs=[{"source_id": case_id, "detail": "request: budget, objective and secondary limit"}],
                rationale=(f"Emergency plan ({reason}): no allocation is made because the agent and the "
                           f"deterministic fallback both failed; all ${money(request.budget_usd)} stays unallocated "
                           f"until the case can be rerun."))


def _submit(session: CaseSession, args: dict, trace: dict,
            number: int) -> tuple[dict, tuple[Plan, Constraints, GateResult] | None]:
    """Assemble and gate one submission; returns the model-facing result and the checked plan."""
    try:
        constraints = Constraints.from_json(args.get("constraints") or {})
        pairs = pairs_for(session, constraints)
        plan = build_plan(session, args, pairs)
        gate = check_plan(plan, session.evidence, pairs, constraints)
    except Exception as err:  # malformed arguments go back to the model as a violation
        result = {"accepted": False, "violations": [{"code": "malformed_submission",
                                                     "message": f"{type(err).__name__}: {err}"}],
                  "allocation_diff": []}
        _record_submission(trace, number, args, result)
        return result, None
    result = gate_report(gate, citation_violations(plan, session.seen))
    _record_submission(trace, number, args, result)
    return result, (plan, constraints, gate)


def _record_submission(trace: dict, number: int, args: dict, result: dict) -> None:
    """Log a submission as a tool call and as a gate result."""
    trace["gate_results"].append({"submission": number, **result})
    trace["tool_calls"].append({"tool": "submit_plan", "arguments": args,
                                "summary": "accepted" if result["accepted"] else
                                f"rejected: {len(result['violations'])} violation(s)",
                                **payload_size(result)})


def _record_usage(trace: dict, response: Any) -> None:
    """Add one model turn's tokens to the trace."""
    usage = trace["usage"]
    keys = ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens", "thinking_tokens")
    for key in keys:
        usage[key] += response.usage.get(key, 0)
    usage["cached_calls" if response.from_cache else "llm_calls"] += 1
    trace["max_prompt_tokens"] = max(trace["max_prompt_tokens"], response.usage.get("input_tokens", 0))
    trace["turns"].append({"function_calls": [c["name"] for c in response.function_calls],
                           **{key: response.usage.get(key, 0) for key in keys},
                           "text": response.text[:500], "from_cache": response.from_cache,
                           "attempts": response.attempts, "latency_s": round(response.latency_s, 3)})


def _write_trace(run_dir: Path, case_id: str, trace: dict) -> None:
    """runs/<run_id>/traces/<case_id>.json"""
    path = Path(run_dir) / "traces" / f"{case_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(trace), indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
