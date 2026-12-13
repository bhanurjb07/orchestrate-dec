"""Tests for the deterministic metric engine (agent/metrics.py)."""

import csv
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import (DEFAULT_DATASET, AdLimitSplit, CaseEvidence, CutoffSplit, Dataset,  # noqa: E402
                        Delivery, OutcomeReport, PeerEvidence, Request, Scope, SecondaryReport,
                        split_reports)
from agent.metrics import pair_metrics, primary_metric, secondary_metric  # noqa: E402

AS_OF = date(2026, 1, 10)
EMPTY = CutoffSplit((), ())


def request(**overrides) -> Request:
    """A cost_per_outcome request with a <= 10% limit, overridable per test."""
    fields = dict(case_id="case_t", campaign_id="campaign_t", question="Q", as_of=AS_OF,
                  decision_deadline=None, budget_usd=100.0, objective="cost_per_outcome",
                  success_event="sale", outcome_value_usd=None, incentive_cost_usd=None,
                  secondary_metric="return_rate", secondary_operator="<=",
                  secondary_limit_pct=10.0, source="sample")
    fields.update(overrides)
    return Request(**fields)


def scope(scope_id: str = "scope_1", eligible: bool = True) -> Scope:
    """A scope with only the fields metrics care about."""
    return Scope(scope_id, "case_t", "US", "R", "aud", "FB", "feed", "mobile", "iOS", "en", "18+",
                 eligible, 50.0)


def delivery(delivery_id: str, spend: float, scope_id: str = "scope_1", ad_id: str = "ad_1") -> Delivery:
    """A delivery of ad_1 in scope_1 unless told otherwise."""
    return Delivery(delivery_id, scope_id, ad_id, date(2026, 1, 1), 100, 10, 10, None, spend)


def outcome(report_id: str, delivery_id: str, count, reported: str, settles: str | None = None,
            definition: str | None = None) -> OutcomeReport:
    """An outcome-stage report for the 'sale' event."""
    return OutcomeReport(report_id, delivery_id, "sale", "outcome", count, date.fromisoformat(reported),
                         date.fromisoformat(settles) if settles else None, definition)


def secondary(report_id: str, delivery_id: str, num, den: int, reported: str,
              settles: str | None = None) -> SecondaryReport:
    """A return_rate report."""
    return SecondaryReport(report_id, delivery_id, "return_rate", num, den, 3,
                           date.fromisoformat(reported), date.fromisoformat(settles) if settles else None)


def evidence(deliveries, outcomes=(), secondaries=(), scopes=None, **req) -> CaseEvidence:
    """Assemble a CaseEvidence, splitting reports at AS_OF like the data layer does."""
    return CaseEvidence(
        request=request(**req), brief=None, scopes=tuple(scopes or [scope()]),
        deliveries=tuple(deliveries), ads=(),
        outcome_reports=split_reports(outcomes, AS_OF),
        secondary_reports=split_reports(secondaries, AS_OF),
        ad_limits=AdLimitSplit((), (), ()), ab_arms=EMPTY, video_segments=EMPTY,
        peers=PeerEvidence((), (), (), EMPTY, EMPTY, EMPTY),
    )


def test_latest_visible_report_wins() -> None:
    ev = evidence([delivery("d_1", 60.0)],
                  outcomes=[outcome("o_1", "d_1", 4, "2026-01-05"),
                            outcome("o_2", "d_1", 6, "2026-01-08", definition="Signed review."),
                            outcome("o_3", "d_1", 12, "2026-01-11")])  # after cutoff: ignored
    p = primary_metric(ev, "ad_1", "scope_1")
    assert (p.value, p.status, p.qualifying_outcomes) == (10.0, "confirmed", 6)
    assert "o_2" in p.source_ids and "o_1" not in p.source_ids and "o_3" not in p.source_ids
    assert p.notes == ("o_2: Signed review.",) and p.needs_review


def test_pooling_sums_before_dividing() -> None:
    ev = evidence([delivery("d_1", 30.0), delivery("d_2", 70.0)],
                  outcomes=[outcome("o_1", "d_1", 1, "2026-01-05"), outcome("o_2", "d_2", 2, "2026-01-05")],
                  secondaries=[secondary("s_1", "d_1", 1, 10, "2026-01-05"),
                               secondary("s_2", "d_2", 0, 30, "2026-01-05")])
    p = primary_metric(ev, "ad_1", "scope_1")
    s = secondary_metric(ev, "ad_1", "scope_1")
    assert (p.spend_usd, p.qualifying_outcomes, p.value) == (100.0, 3, 33.33)  # not mean(30, 35)
    assert (s.numerator, s.denominator, s.value, s.meets_limit) == (1, 40, 2.5, True)


def test_pending_secondary_gives_null_meets_limit() -> None:
    ev = evidence([delivery("d_1", 60.0)],
                  secondaries=[secondary("s_1", "d_1", None, 20, "2026-01-10", settles="2026-01-12"),
                               secondary("s_2", "d_1", 0, 20, "2026-01-12")])
    s = secondary_metric(ev, "ad_1", "scope_1")
    assert (s.value, s.status, s.meets_limit) == (None, "pending", None)


def test_zero_outcomes_is_unavailable() -> None:
    ev = evidence([delivery("d_1", 60.0)], outcomes=[outcome("o_1", "d_1", 0, "2026-01-05")])
    p = primary_metric(ev, "ad_1", "scope_1")
    assert (p.value, p.status, p.qualifying_outcomes) == (None, "unavailable", 0)


def test_missing_report_is_unavailable() -> None:
    p = primary_metric(evidence([delivery("d_1", 60.0)]), "ad_1", "scope_1")
    assert p.status == "unavailable" and p.value is None and p.notes


def test_pending_outcome_count() -> None:
    ev = evidence([delivery("d_1", 60.0)],
                  outcomes=[outcome("o_1", "d_1", None, "2026-01-09", settles="2026-01-12")])
    assert primary_metric(ev, "ad_1", "scope_1").status == "pending"


def test_greater_equal_operator() -> None:
    ev = evidence([delivery("d_1", 60.0)], secondary_operator=">=", secondary_limit_pct=80.0,
                  secondaries=[secondary("s_1", "d_1", 16, 20, "2026-01-05")])
    s = secondary_metric(ev, "ad_1", "scope_1")
    assert (s.value, s.operator, s.meets_limit) == (80.0, ">=", True)


def test_net_value_needs_a_unit_value() -> None:
    ev = evidence([delivery("d_1", 60.0)], objective="net_value",
                  outcomes=[outcome("o_1", "d_1", 5, "2026-01-05")])
    missing = primary_metric(ev, "ad_1", "scope_1")
    supplied = primary_metric(ev, "ad_1", "scope_1", value_per_outcome={"ad_1": 20.0})
    assert (missing.status, missing.value) == ("unavailable", None)
    assert (supplied.status, supplied.value) == ("confirmed", 40.0)


def test_pairs_cover_eligible_scopes_only() -> None:
    ev = evidence([delivery("d_1", 60.0), delivery("d_2", 60.0, scope_id="scope_2")],
                  scopes=[scope("scope_1"), scope("scope_2", eligible=False)])
    assert [(p.ad_id, p.scope_id) for p in pair_metrics(ev)] == [("ad_1", "scope_1")]


@pytest.mark.skipif(not (DEFAULT_DATASET / "sample_output.csv").exists(), reason="dataset/ missing")
def test_case_01_matches_sample_exactly() -> None:
    with open(DEFAULT_DATASET / "sample_output.csv", encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
    expected = {(m["ad_variant_id"], m["scope"]["scope_id"]): m
                for m in json.loads(row["decision_metrics_json"])}
    ours = {(p.ad_id, p.scope_id): p.to_json() for p in pair_metrics(Dataset().case_evidence("case_01"))}
    assert ours.keys() == expected.keys() and len(ours) == 4
    for k, m in ours.items():
        assert m["primary"] == expected[k]["primary"]
        assert m["secondary"] == expected[k]["secondary"]
