"""Tests for the plan gate (agent/gate.py)."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.allocate import allocate  # noqa: E402
from agent.data import DEFAULT_DATASET, Dataset  # noqa: E402
from agent.gate import check_plan  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402
from agent.plan import Plan, decision_metrics_from  # noqa: E402
from agent.validate import Context  # noqa: E402
from builders import pair_evidence, scope  # noqa: E402

ROWS = [("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20),   # $5, 5%: passes
        ("d_2", "ad_2", "scope_1", 50.0, 20, 5, 20),   # $2.50, 25%: fails the 10% limit
        ("d_3", "ad_1", "scope_2", 50.0, 10, 1, 20)]   # ineligible scope


@pytest.fixture()
def case():
    """Synthetic evidence, its pair metrics, and a validator context that knows its IDs."""
    ev = pair_evidence(ROWS, scopes=[scope("scope_1"), scope("scope_2", eligible=False)])
    pairs = pair_metrics(ev)
    context = SimpleNamespace(
        dataset=SimpleNamespace(ads={"ad_1": None, "ad_2": None}, scopes={s.scope_id: s for s in ev.scopes}),
        dates={"case_t": None, "d_1": None}, arms={})
    return ev, pairs, context


def plan_for(ev, pairs, allocations=None, **overrides) -> Plan:
    """A plan built from the reference allocation unless allocations are given."""
    ref = allocate(ev, pairs)
    allocations = ref.allocations if allocations is None else allocations
    spent = sum(a["allocation_usd"] for a in allocations)
    fields = dict(case_id="case_t", allocations=allocations,
                  unallocated_budget_usd=ev.request.budget_usd - spent,
                  decision_metrics=decision_metrics_from(pairs),
                  evidence_refs=[{"source_id": "d_1", "detail": "ad_1 delivery"}], rationale="Fund ad_1.")
    fields.update(overrides)
    return Plan(**fields)


def alloc(ad_id: str, scope_id: str, usd: float) -> dict:
    """One allocation entry."""
    return {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": usd}


def codes(result) -> set[str]:
    """Violation codes."""
    return {v.code for v in result.violations}


def test_reference_plan_is_accepted_without_diff(case) -> None:
    ev, pairs, ctx = case
    result = check_plan(plan_for(ev, pairs), ev, pairs, context=ctx)
    assert result.accepted and result.violations == () and result.diff == ()


def test_over_budget_rejected(case) -> None:
    ev, pairs, ctx = case
    plan = plan_for(ev, pairs, [alloc("ad_1", "scope_1", 50.0), alloc("ad_1", "scope_1", 60.0)],
                    unallocated_budget_usd=0)
    result = check_plan(plan, ev, pairs, context=ctx)
    assert not result.accepted and {"over_budget", "scope_cap_exceeded"} <= codes(result)


def test_ineligible_scope_rejected(case) -> None:
    ev, pairs, ctx = case
    result = check_plan(plan_for(ev, pairs, [alloc("ad_1", "scope_2", 40.0)]), ev, pairs, context=ctx)
    assert "ineligible_scope" in codes(result) and not result.accepted


def test_failed_secondary_rejected_and_diffed(case) -> None:
    ev, pairs, ctx = case
    result = check_plan(plan_for(ev, pairs, [alloc("ad_2", "scope_1", 50.0)]), ev, pairs, context=ctx)
    assert "secondary_fails_limit" in codes(result)
    diff = {(d.ad_id, d.scope_id): d for d in result.diff}
    assert (diff[("ad_2", "scope_1")].plan_usd, diff[("ad_2", "scope_1")].reference_reason) == \
           (50.0, "secondary_fails_limit")
    assert diff[("ad_1", "scope_1")].reference_usd == 50.0


def test_wrong_metric_value_rejected(case) -> None:
    ev, pairs, ctx = case
    metrics = decision_metrics_from(pairs)
    metrics[0]["primary"]["value"] = 4.0
    result = check_plan(plan_for(ev, pairs, decision_metrics=metrics), ev, pairs, context=ctx)
    assert any(v.code == "metric_mismatch" and "primary.value" in v.message for v in result.violations)


def test_allocation_differing_from_reference_is_diff_not_violation(case) -> None:
    ev, pairs, ctx = case
    result = check_plan(plan_for(ev, pairs, [alloc("ad_1", "scope_1", 30.0)]), ev, pairs, context=ctx)
    assert result.accepted
    assert [(d.plan_usd, d.reference_usd, d.reference_reason) for d in result.diff] == \
           [(30.0, 50.0, "scope_cap_binding")]


def test_gate_does_not_modify_plan(case) -> None:
    ev, pairs, ctx = case
    plan = plan_for(ev, pairs, [alloc("ad_2", "scope_1", 50.0)])
    before = plan.to_row()
    check_plan(plan, ev, pairs, context=ctx)
    assert plan.to_row() == before


# ---------- official sample answers must pass the hard checks ----------

def _sample_rows() -> list[dict]:
    path = DEFAULT_DATASET / "sample_output.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def real():
    """Real dataset and validator context, loaded once."""
    dataset = Dataset()
    return dataset, Context(dataset)


@pytest.mark.skipif(not _sample_rows(), reason="dataset/ missing")
@pytest.mark.parametrize("row", _sample_rows(), ids=lambda r: r["case_id"])
def test_sample_plans_pass_gate(row, real) -> None:
    dataset, ctx = real
    ev = dataset.case_evidence(row["case_id"])
    result = check_plan(Plan.from_row(row), ev, pair_metrics(ev), context=ctx)
    assert result.accepted, result.violations
