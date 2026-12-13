"""Tests for the reference allocator (agent/allocate.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.allocate import allocate  # noqa: E402
from agent.constraints import Constraints  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402
from builders import limit, pair_evidence, scope  # noqa: E402


def run(ev, constraints=None):
    """Allocate with the engine's own pair metrics."""
    return allocate(ev, pair_metrics(ev), constraints)


def amounts(result) -> list[tuple[str, str, float]]:
    """(ad, scope, amount) in decision order."""
    return [(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in result.allocations]


def trace(result, ad_id: str, scope_id: str = "scope_1"):
    """The trace entry for one pair."""
    return next(t for t in result.trace if (t.ad_id, t.scope_id) == (ad_id, scope_id))


def test_scope_cap_binds() -> None:
    result = run(pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20)]))
    assert amounts(result) == [("ad_1", "scope_1", 50.0)] and result.unallocated_budget_usd == 50.0
    t = trace(result, "ad_1")
    assert (t.status, t.reason, t.scope_cap_usd, t.budget_left_usd) == ("funded", "scope_cap_binding", 50.0, 100.0)


def test_ad_limit_binds_and_next_best_fills_scope() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20),   # $5 per outcome
                        ("d_2", "ad_2", "scope_1", 50.0, 5, 1, 20)],   # $10 per outcome
                       scopes=[scope(cap=80.0)], limits=[limit("lim_1", 30.0)])
    result = run(ev)
    assert amounts(result) == [("ad_1", "scope_1", 30.0), ("ad_2", "scope_1", 50.0)]
    first = trace(result, "ad_1")
    assert (first.reason, first.ad_limit_usd, first.ad_limit_id) == ("ad_limit_binding", 30.0, "lim_1")
    assert trace(result, "ad_2").reason == "scope_cap_binding"


def test_pending_and_failing_secondary_excluded() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 20, None, 20),  # cheapest but pending
                        ("d_2", "ad_2", "scope_1", 50.0, 10, 5, 20),     # 25% fails 10%
                        ("d_3", "ad_3", "scope_1", 50.0, 5, 1, 20)])
    result = run(ev)
    assert amounts(result) == [("ad_3", "scope_1", 50.0)]
    assert trace(result, "ad_1").reason == "secondary_pending"
    assert trace(result, "ad_2").reason == "secondary_fails_limit"


def test_excluded_scope_and_zero_cap() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20),
                        ("d_2", "ad_1", "scope_2", 50.0, 5, 1, 20),
                        ("d_3", "ad_1", "scope_3", 50.0, 5, 1, 20)],
                       scopes=[scope("scope_1"), scope("scope_2"), scope("scope_3", cap=0.0)])
    result = run(ev, Constraints(excluded_scope_ids=("scope_1",)))
    assert amounts(result) == [("ad_1", "scope_2", 50.0)]
    assert trace(result, "ad_1", "scope_1").reason == "excluded_by_request"
    assert trace(result, "ad_1", "scope_3").reason == "scope_cap_zero"


def test_scope_priority_fills_first() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20),   # cheaper
                        ("d_2", "ad_1", "scope_2", 50.0, 5, 1, 20)],
                       scopes=[scope("scope_1", cap=60.0), scope("scope_2", cap=60.0)])
    assert amounts(run(ev)) == [("ad_1", "scope_1", 60.0), ("ad_1", "scope_2", 40.0)]
    result = run(ev, Constraints(scope_priority=("scope_2",)))
    assert amounts(result) == [("ad_1", "scope_2", 60.0), ("ad_1", "scope_1", 40.0)]
    assert trace(result, "ad_1", "scope_1").reason == "budget_binding"


def test_budget_exhausted_and_extra_cap() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20),
                        ("d_2", "ad_1", "scope_2", 50.0, 5, 1, 20)],
                       scopes=[scope("scope_1", cap=100.0), scope("scope_2")])
    result = run(ev, Constraints(extra_scope_caps_usd={"scope_1": 100.0}))
    assert trace(result, "ad_1", "scope_2").reason == "budget_exhausted"
    capped = run(ev, Constraints(extra_scope_caps_usd={"scope_1": 25.0}))
    assert amounts(capped) == [("ad_1", "scope_1", 25.0), ("ad_1", "scope_2", 50.0)]


def test_tie_break_is_deterministic_and_flagged() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 2, 20),   # $5, 10%
                        ("d_2", "ad_2", "scope_1", 50.0, 10, 1, 20)],  # $5, 5% -> wins tie
                       scopes=[scope(cap=60.0)])
    result = run(ev)
    assert amounts(result) == [("ad_2", "scope_1", 60.0)]
    assert "tie_break" in trace(result, "ad_1").flags and trace(result, "ad_2").needs_review


def test_null_scope_cap_and_multiple_limits_flagged() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20)], scopes=[scope(cap=None)],
                       limits=[limit("lim_1", 40.0, effective="2026-01-02", reason="Provisional clearance."),
                               limit("lim_2", 70.0, effective="2026-01-06", reason="Signed clearance."),
                               limit("lim_3", 5.0, effective="2026-01-20", reported="2026-01-08",
                                     reason="Next window.")])
    result = run(ev)
    t = trace(result, "ad_1")
    assert amounts(result) == [("ad_1", "scope_1", 70.0)] and t.ad_limit_id == "lim_2"
    assert {"no_scope_cap_recorded", "multiple_ad_limits_in_force", "future_ad_limit_known"} <= set(t.flags)
    assert t.scope_cap_usd is None and t.needs_review
    assert any("Provisional clearance." in n for n in t.notes) and any("Next window." in n for n in t.notes)


def test_net_value_ranks_by_value_per_dollar() -> None:
    ev = pair_evidence([("d_1", "ad_1", "scope_1", 50.0, 10, 1, 20),   # 10*20-50 = 150 -> 3.0/$
                        ("d_2", "ad_2", "scope_2", 20.0, 5, 1, 20)],   # 5*20-20 = 80 -> 4.0/$
                       scopes=[scope("scope_1"), scope("scope_2")],
                       objective="net_value", outcome_value_usd=20.0)
    assert amounts(run(ev)) == [("ad_2", "scope_2", 50.0), ("ad_1", "scope_1", 50.0)]
