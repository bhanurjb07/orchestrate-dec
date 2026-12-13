"""Tests for the agent's read-only tools (agent/tools.py)."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.allocate import allocate  # noqa: E402
from agent.constraints import CONSTRAINTS_JSON_SCHEMA, Constraints  # noqa: E402
from agent.data import DEFAULT_DATASET, Dataset  # noqa: E402
from agent.plan import PLAN_JSON_SCHEMA  # noqa: E402
from agent.tools import TOOLS, CaseSession, tool_specs  # noqa: E402

pytestmark = pytest.mark.skipif(not (DEFAULT_DATASET / "ads.sqlite").exists(), reason="dataset/ missing")

GEMINI_KEYWORDS = {"type", "properties", "required", "items", "enum", "description", "nullable"}
GEMINI_TYPES = {"object", "string", "number", "integer", "boolean", "array"}
NO_CONSTRAINTS = {"excluded_scopes": [], "scope_caps": [], "per_ad_values": [],
                  "scope_priority": None, "test_prices": None, "test_result_needed_by": None}


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """Real dataset, loaded once."""
    return Dataset()


def all_calls(session: CaseSession) -> list[tuple[str, dict]]:
    """Every tool with every ID argument this case offers."""
    ev = session.evidence
    deliveries = [d.delivery_id for d in ev.deliveries + ev.peers.deliveries]
    ads = [a.ad_id for a in ev.ads + ev.peers.ads]
    calls = [(name, {}) for name in ("get_request", "get_brief", "list_scopes", "get_pair_metrics",
                                     "get_ad_limits", "get_comparisons", "get_peer_benchmarks")]
    calls += [("get_delivery_reports", {"delivery_id": d}) for d in deliveries]
    calls += [("get_video_segments", {"delivery_id": d}) for d in deliveries]
    calls += [("get_ad", {"ad_id": a}) for a in ads]
    calls += [("simulate_allocation", NO_CONSTRAINTS),
              ("estimate_test_cost", {"per_arm_usd": 25, "available_usd": 60, "result_needed_by": "2026-07-01",
                                      "start_date": "2026-06-20", "delivery_days": 3, "reporting_days": 2})]
    return calls


# ---------- schema subset ----------

def schema_problems(schema, path: str = "$") -> list[str]:
    """Keywords or types outside the Gemini subset, and required keys missing from properties."""
    if not isinstance(schema, dict):
        return [f"{path}: schema is not an object"]
    problems = [f"{path}: keyword {k!r} not allowed" for k in schema if k not in GEMINI_KEYWORDS]
    kind = schema.get("type")
    if not isinstance(kind, str) or kind not in GEMINI_TYPES:
        problems.append(f"{path}: type {kind!r} not allowed")
    if "enum" in schema and (kind != "string" or not all(isinstance(v, str) for v in schema["enum"])):
        problems.append(f"{path}: enum must be a list of strings on a string type")
    if kind == "object":
        props = schema.get("properties", {})
        problems += [f"{path}: required {r!r} not in properties" for r in schema.get("required", []) if r not in props]
        for name, sub in props.items():
            problems += schema_problems(sub, f"{path}.{name}")
    if kind == "array":
        problems += schema_problems(schema.get("items"), f"{path}[]")
    return problems


def test_schema_checker_catches_forbidden_keywords() -> None:
    bad = {"type": "object", "properties": {"a": {"type": ["string", "null"]}, "b": {"anyOf": []}},
           "required": ["c"], "additionalProperties": False}
    found = " ".join(schema_problems(bad))
    assert "additionalProperties" in found and "anyOf" in found and "'c'" in found and "$.a: type" in found


@pytest.mark.parametrize("name,schema", [(s["name"], s["parameters"]) for s in tool_specs()]
                         + [("CONSTRAINTS_JSON_SCHEMA", CONSTRAINTS_JSON_SCHEMA),
                            ("PLAN_JSON_SCHEMA", PLAN_JSON_SCHEMA)])
def test_schemas_stay_in_gemini_subset(name, schema) -> None:
    assert schema["type"] == "object"
    assert schema_problems(schema) == []


def test_tool_specs_are_complete() -> None:
    specs = tool_specs()
    assert [s["name"] for s in specs] == list(TOOLS)
    assert all(len(s["description"]) > 80 for s in specs)
    assert "submit_plan" not in TOOLS


def test_constraints_schema_shape_round_trips() -> None:
    data = {**NO_CONSTRAINTS,
            "scope_caps": [{"scope_id": "scope_1", "max_usd": 40, "quote": "cap it at $40"}],
            "per_ad_values": [{"ad_id": "ad_1", "value_usd": 22, "effective_on": None, "quote": "$22 per unit"}],
            "test_prices": {"per_arm_usd": 25, "one_time_fees_usd": None, "quote": "$25 for each arm"}}
    c = Constraints.from_json(data)
    assert c.extra_scope_caps_usd == {"scope_1": 40.0} and c.test_prices.per_arm_usd == 25
    assert c.quotes_for("per_ad_value_usd") == ["$22 per unit"]


# ---------- behaviour on case_01 ----------

def test_every_tool_works_on_case_01(dataset) -> None:
    session = CaseSession(dataset, "case_01")
    called = set()
    for name, args in all_calls(session):
        result = session.call(name, args)
        assert "error" not in result, (name, args, result)
        json.dumps(result, allow_nan=False)
        called.add(name)
    assert called == set(TOOLS)
    assert len(session.calls) == len(all_calls(session))


def test_errors_never_raise(dataset) -> None:
    session = CaseSession(dataset, "case_01")
    assert "error" in session.call("get_ad", {"ad_id": "ad_999"})
    assert "error" in session.call("get_delivery_reports", {"delivery_id": "delivery_99999"})
    assert "error" in session.call("get_video_segments", {"delivery_id": "delivery_200"})  # another case
    assert "error" in session.call("get_delivery_reports", {})                            # missing argument
    assert "error" in session.call("no_such_tool", {})
    assert session.seen == set()


def test_request_question_marked_untrusted(dataset) -> None:
    result = CaseSession(dataset, "case_01").call("get_request")
    assert "Untrusted" in result["question"]["trust"] and result["question"]["text"].startswith("Boston")


def test_seen_grows_with_returned_ids_only(dataset) -> None:
    session = CaseSession(dataset, "case_01")
    session.call("list_scopes")
    assert session.seen == {"case_01", "scope_29", "scope_110"}
    session.call("get_delivery_reports", {"delivery_id": "delivery_04"})
    assert {"delivery_04", "secondary-report_04", "outcome-report_08", "ad_12"} <= session.seen
    assert "secondary-report_05" not in session.seen and "delivery_01" not in session.seen
    returned = json.dumps([session.call("get_ad_limits")])
    assert "ad-limit_01" in session.seen and "ad-limit_01" in returned


def test_simulate_with_empty_constraints_equals_allocate(dataset) -> None:
    session = CaseSession(dataset, "case_01")
    result = session.call("simulate_allocation", NO_CONSTRAINTS)
    reference = allocate(session.evidence, session.pairs, Constraints())
    assert result["allocations"] == reference.allocations
    assert result["unallocated_budget_usd"] == reference.unallocated_budget_usd == 15
    assert [(t["ad_id"], t["scope_id"], t["reason"]) for t in result["trace"]] == \
           [(t.ad_id, t.scope_id, t.reason) for t in reference.trace]


@pytest.mark.parametrize("case_id,available,fits", [("case_636", 60, True), ("case_637", 30, False)])
def test_estimate_test_cost_matches_samples(dataset, case_id, available, fits) -> None:
    session = CaseSession(dataset, case_id)
    left = session.call("simulate_allocation", NO_CONSTRAINTS)["unallocated_budget_usd"]
    assert left == available
    result = session.call("estimate_test_cost", {"per_arm_usd": 25, "arms": 2, "available_usd": left})
    assert (result["estimated_cost_usd"], result["fits_budget"]) == (50, fits)


def test_estimate_test_cost_deadline(dataset) -> None:
    session = CaseSession(dataset, "case_01")
    args = {"per_arm_usd": 22, "one_time_fees_usd": 6, "available_usd": 60, "start_date": "2026-01-28",
            "delivery_days": 2, "reporting_days": 2}
    on_time = session.call("estimate_test_cost", {**args, "result_needed_by": "2026-02-01"})
    late = session.call("estimate_test_cost", {**args, "result_needed_by": "2026-01-31"})
    assert on_time["estimated_cost_usd"] == 50 and on_time["expected_result_date"] == "2026-02-01"
    assert on_time["fits_deadline"] is True and late["fits_deadline"] is False


# ---------- leak test ----------

def after_cutoff_ids(session: CaseSession) -> set[str]:
    """IDs of every record this case must not reveal."""
    ev = session.evidence
    ids = set()
    for source in (ev, ev.peers):
        ids |= {r.report_id for r in source.outcome_reports.after_cutoff}
        ids |= {r.report_id for r in source.secondary_reports.after_cutoff}
        ids |= {s.segment_report_id for s in source.video_segments.after_cutoff}
    ids |= {l.limit_id for l in ev.ad_limits.reported_after_cutoff}
    return ids


@pytest.mark.parametrize("case_id", [
    cid for cid, r in (Dataset().requests.items() if (DEFAULT_DATASET / "ads.sqlite").exists() else [])
    if r.source == "sample"])
def test_no_tool_leaks_after_cutoff_records(dataset, case_id) -> None:
    session = CaseSession(dataset, case_id)
    output = json.dumps([session.call(name, args) for name, args in all_calls(session)], ensure_ascii=False)
    hidden = after_cutoff_ids(session)
    leaked = [i for i in hidden if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w])", output)]
    assert leaked == []
    assert not hidden & session.seen
    visible_reasons = {l.reason for l in session.evidence.ad_limits.in_force + session.evidence.ad_limits.future_effective}
    late_reasons = {l.reason for l in session.evidence.ad_limits.reported_after_cutoff} - visible_reasons
    assert [r for r in late_reasons if r and json.dumps(r, ensure_ascii=False)[1:-1] in output] == []
    as_of = session.evidence.request.as_of.isoformat()
    late_dates = re.findall(r'"reported_on": "(\d{4}-\d{2}-\d{2})"', output)
    assert all(d <= as_of for d in late_dates)
