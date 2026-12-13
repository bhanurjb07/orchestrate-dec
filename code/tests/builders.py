"""Hand-built CaseEvidence objects for unit tests (no dataset files needed)."""

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import (AdLimit, AdLimitSplit, CaseEvidence, CutoffSplit, Delivery,  # noqa: E402
                        OutcomeReport, PeerEvidence, Request, Scope, SecondaryReport,
                        split_limits, split_reports)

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


def scope(scope_id: str = "scope_1", eligible: bool | None = True, cap: float | None = 50.0) -> Scope:
    """A scope with only the fields metrics and allocation care about."""
    return Scope(scope_id, "case_t", "US", "R", "aud", "FB", "feed", "mobile", "iOS", "en", "18+",
                 eligible, cap)


def delivery(delivery_id: str, spend: float, scope_id: str = "scope_1", ad_id: str = "ad_1") -> Delivery:
    """A delivery of ad_1 in scope_1 unless told otherwise."""
    return Delivery(delivery_id, scope_id, ad_id, date(2026, 1, 1), 100, 10, 10, None, spend)


def outcome(report_id: str, delivery_id: str, count, reported: str = "2026-01-05",
            settles: str | None = None, definition: str | None = None) -> OutcomeReport:
    """An outcome-stage report for the 'sale' event."""
    return OutcomeReport(report_id, delivery_id, "sale", "outcome", count, date.fromisoformat(reported),
                         date.fromisoformat(settles) if settles else None, definition)


def secondary(report_id: str, delivery_id: str, num, den: int, reported: str = "2026-01-05",
              settles: str | None = None) -> SecondaryReport:
    """A return_rate report."""
    return SecondaryReport(report_id, delivery_id, "return_rate", num, den, 3,
                           date.fromisoformat(reported), date.fromisoformat(settles) if settles else None)


def limit(limit_id: str, max_usd: float, scope_id: str = "scope_1", ad_id: str = "ad_1",
          effective: str = "2026-01-05", reported: str | None = None, reason: str = "Clearance.") -> AdLimit:
    """An ad limit, reported on its effective date unless told otherwise."""
    return AdLimit(limit_id, scope_id, ad_id, max_usd, None, date.fromisoformat(effective),
                   date.fromisoformat(reported or effective), reason)


def evidence(deliveries, outcomes=(), secondaries=(), scopes=None, limits=(), **req) -> CaseEvidence:
    """Assemble a CaseEvidence, splitting at AS_OF like the data layer does."""
    request_ = request(**req)
    return CaseEvidence(
        request=request_, brief=None, scopes=tuple(scopes or [scope()]),
        deliveries=tuple(deliveries), ads=(),
        outcome_reports=split_reports(outcomes, request_.as_of),
        secondary_reports=split_reports(secondaries, request_.as_of),
        ad_limits=split_limits(limits, request_.as_of) if limits else AdLimitSplit((), (), ()),
        ab_arms=EMPTY, video_segments=EMPTY,
        peers=PeerEvidence((), (), (), EMPTY, EMPTY, EMPTY),
    )


def pair_evidence(rows, scopes=None, limits=(), **req) -> CaseEvidence:
    """Evidence from (delivery_id, ad_id, scope_id, spend, outcomes, num, den) rows; num None = pending."""
    deliveries, outcomes, secondaries = [], [], []
    for i, (did, ad_id, scope_id, spend, count, num, den) in enumerate(rows, start=1):
        deliveries.append(delivery(did, spend, scope_id, ad_id))
        outcomes.append(outcome(f"o_{i}", did, count))
        secondaries.append(secondary(f"s_{i}", did, num, den, "2026-01-09",
                                     settles=None if num is not None else "2026-01-12"))
    return evidence(deliveries, outcomes, secondaries, scopes=scopes, limits=limits, **req)
