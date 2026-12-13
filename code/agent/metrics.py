"""Deterministic metric engine: every number in decision_metrics_json comes from here.

Uses only `visible` reports from CaseEvidence. Free-text notes are attached verbatim and
flagged for the agent (needs_review); they are never parsed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping, TypeVar

from agent.data import CaseEvidence, Delivery, OutcomeReport, SecondaryReport

CONFIRMED, PENDING, UNAVAILABLE = "confirmed", "pending", "unavailable"
PRIMARY_UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}
OPERATORS = ("<=", ">=")

R = TypeVar("R", OutcomeReport, SecondaryReport)


@dataclass(frozen=True)
class MetricValue:
    """One reported metric with the counts and sources behind it."""
    name: str
    value: float | None
    unit: str
    status: str
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    numerator: int | None = None
    denominator: int | None = None
    operator: str | None = None
    limit: float | None = None
    meets_limit: bool | None = None
    source_ids: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    needs_review: bool = False


@dataclass(frozen=True)
class PairMetrics:
    """Primary and secondary metric for one (ad, scope) pair."""
    ad_id: str
    scope_id: str
    delivery_ids: tuple[str, ...]
    primary: MetricValue
    secondary: MetricValue

    def to_json(self, rate_counts: bool = False) -> dict:
        """Return the decision_metrics_json object for this pair, shaped like the samples."""
        p, s = self.primary, self.secondary
        value = int(p.value) if p.unit == "count" and p.value is not None else p.value
        secondary = {"name": s.name, "value": s.value, "unit": s.unit, "status": s.status,
                     "operator": s.operator, "limit": s.limit, "meets_limit": s.meets_limit}
        if rate_counts:
            secondary.update(numerator=s.numerator, denominator=s.denominator)
        return {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": p.spend_usd,
            "qualifying_outcomes": p.qualifying_outcomes,
            "primary": {"name": p.name, "value": value, "unit": p.unit, "status": p.status},
            "secondary": secondary,
        }


# ---------- report selection ----------

@dataclass(frozen=True)
class _Pick:
    """The latest visible report per delivery, and the status it implies."""
    reports: tuple = ()
    status: str = CONFIRMED
    notes: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


def latest(reports: Iterable[R]) -> R | None:
    """Return the report with the latest reported_on (ties: highest report number)."""
    def key(r: R) -> tuple[date, int]:
        tail = r.report_id.rpartition("_")[2]
        return r.reported_on, int(tail) if tail.isdigit() else 0
    return max(reports, key=key, default=None)


def _report_status(value: int | None, settles_on: date | None, as_of: date) -> str:
    """Status of one report: confirmed, pending (unsettled) or unavailable."""
    settled = settles_on is None or settles_on <= as_of
    if value is not None:
        return CONFIRMED if settled else PENDING
    return PENDING if not settled else UNAVAILABLE


def _worst(statuses: Iterable[str]) -> str:
    """Combine statuses: any unavailable wins, then pending, else confirmed."""
    statuses = set(statuses)
    for status in (UNAVAILABLE, PENDING):
        if status in statuses:
            return status
    return CONFIRMED


def _pick(deliveries: Iterable[Delivery], reports: Iterable[R], value_attr: str,
          as_of: date) -> _Pick:
    """Take the latest visible report for each delivery and combine their statuses."""
    reports = list(reports)
    chosen, statuses, notes, missing = [], [], [], []
    for d in deliveries:
        report = latest(r for r in reports if r.delivery_id == d.delivery_id)
        if report is None:
            missing.append(d.delivery_id)
            statuses.append(UNAVAILABLE)
            continue
        chosen.append(report)
        statuses.append(_report_status(getattr(report, value_attr), report.settles_on, as_of))
        note = getattr(report, "measurement_definition", None)
        if note:
            notes.append(f"{report.report_id}: {note}")
    return _Pick(tuple(chosen), _worst(statuses), tuple(notes), tuple(missing))


def _sources(deliveries: Iterable[Delivery], pick: _Pick) -> tuple[str, ...]:
    """Delivery IDs followed by the report IDs used."""
    return tuple(d.delivery_id for d in deliveries) + tuple(r.report_id for r in pick.reports)


def _missing_notes(pick: _Pick, what: str) -> tuple[str, ...]:
    """Notes naming deliveries with no visible report."""
    return tuple(f"{d}: no visible {what} report by as_of" for d in pick.missing)


# ---------- metrics ----------

def pair_deliveries(evidence: CaseEvidence, ad_id: str, scope_id: str) -> tuple[Delivery, ...]:
    """All deliveries of one ad in one scope."""
    return tuple(d for d in evidence.deliveries if d.ad_id == ad_id and d.scope_id == scope_id)


def primary_metric(evidence: CaseEvidence, ad_id: str, scope_id: str,
                   value_per_outcome: Mapping[str, float] | None = None) -> MetricValue:
    """Primary metric for one (ad, scope) from the latest visible outcome reports."""
    return primary_for_deliveries(evidence, pair_deliveries(evidence, ad_id, scope_id), value_per_outcome)


def primary_for_deliveries(evidence: CaseEvidence, deliveries: Iterable[Delivery],
                           value_per_outcome: Mapping[str, float] | None = None) -> MetricValue:
    """Primary metric pooled over any deliveries (e.g. one A/B arm)."""
    req = evidence.request
    if req.objective not in PRIMARY_UNITS:
        raise ValueError(f"unknown objective {req.objective!r}")
    deliveries = tuple(deliveries)
    ads = {d.ad_id for d in deliveries}
    ad_id = next(iter(ads)) if len(ads) == 1 else None
    spend = sum(d.spend_usd for d in deliveries)
    outcome_reports = (r for r in evidence.outcome_reports.visible
                       if r.event == req.success_event and r.stage == "outcome")
    pick = _pick(deliveries, outcome_reports, "count", req.as_of)
    notes = list(pick.notes) + list(_missing_notes(pick, "outcome"))
    outcomes = sum(r.count for r in pick.reports if r.count is not None)
    base = dict(name=req.objective, unit=PRIMARY_UNITS[req.objective], spend_usd=spend,
                source_ids=_sources(deliveries, pick))
    if pick.status != CONFIRMED:
        return MetricValue(value=None, status=pick.status, qualifying_outcomes=None,
                           notes=tuple(notes), needs_review=bool(notes), **base)

    value, status = _objective_value(req.objective, spend, outcomes, ad_id, req, value_per_outcome,
                                     notes)
    return MetricValue(value=value, status=status, qualifying_outcomes=outcomes,
                       notes=tuple(notes), needs_review=bool(notes), **base)


def _objective_value(objective: str, spend: float, outcomes: int, ad_id: str | None, req,
                     value_per_outcome: Mapping[str, float] | None,
                     notes: list[str]) -> tuple[float | None, str]:
    """Apply the objective formula to settled spend and outcome counts."""
    if objective == "max_confirmed_outcomes":
        return float(outcomes), CONFIRMED
    if objective == "cost_per_outcome":
        if outcomes == 0:
            notes.append("zero qualifying outcomes: cost per outcome undefined")
            return None, UNAVAILABLE
        return round(spend / outcomes, 2), CONFIRMED
    unit_value = req.outcome_value_usd
    if unit_value is None and value_per_outcome and ad_id is not None:
        unit_value = value_per_outcome.get(ad_id)
    if req.incentive_cost_usd is not None:
        notes.append(f"incentive_cost_usd={req.incentive_cost_usd} is set but not deducted; "
                     "the agent must decide whether the per-outcome value already nets it")
    if unit_value is None:
        notes.append("no per-outcome value: outcome_value_usd is empty and no per-ad value "
                     "was supplied (the value is stated in the question text)")
        return None, UNAVAILABLE
    return round(outcomes * unit_value - spend, 2), CONFIRMED


def secondary_metric(evidence: CaseEvidence, ad_id: str, scope_id: str) -> MetricValue:
    """Secondary rate for one (ad, scope) from the latest visible secondary reports."""
    return secondary_for_deliveries(evidence, pair_deliveries(evidence, ad_id, scope_id))


def secondary_for_deliveries(evidence: CaseEvidence, deliveries: Iterable[Delivery]) -> MetricValue:
    """Secondary rate pooled over any deliveries (e.g. one A/B arm)."""
    req = evidence.request
    if req.secondary_operator not in OPERATORS:
        raise ValueError(f"unknown operator {req.secondary_operator!r}")
    deliveries = tuple(deliveries)
    reports = (r for r in evidence.secondary_reports.visible if r.metric == req.secondary_metric)
    pick = _pick(deliveries, reports, "numerator", req.as_of)
    notes = list(_missing_notes(pick, "secondary"))
    base = dict(name=req.secondary_metric, unit="percent", operator=req.secondary_operator,
                limit=req.secondary_limit_pct, source_ids=_sources(deliveries, pick))
    if pick.status != CONFIRMED:
        return MetricValue(value=None, status=pick.status, notes=tuple(notes),
                           needs_review=bool(notes), **base)
    num = sum(r.numerator for r in pick.reports)
    den = sum(r.denominator or 0 for r in pick.reports)
    if den == 0:
        notes.append("zero denominator: rate undefined")
        return MetricValue(value=None, status=UNAVAILABLE, numerator=num, denominator=den,
                           notes=tuple(notes), needs_review=True, **base)
    rate = round(num / den * 100, 2)
    return MetricValue(value=rate, status=CONFIRMED, numerator=num, denominator=den,
                       meets_limit=meets_limit(rate, req.secondary_operator, req.secondary_limit_pct),
                       notes=tuple(notes), needs_review=bool(notes), **base)


def meets_limit(value: float, operator: str, limit: float) -> bool:
    """Compare a rate with the client's limit."""
    return value <= limit if operator == "<=" else value >= limit


def pair_metrics(evidence: CaseEvidence,
                 value_per_outcome: Mapping[str, float] | None = None) -> list[PairMetrics]:
    """One PairMetrics per (ad, eligible scope) with at least one delivery."""
    eligible = {s.scope_id for s in evidence.eligible_scopes}
    pairs = sorted({(d.scope_id, d.ad_id) for d in evidence.deliveries if d.scope_id in eligible})
    return [
        PairMetrics(
            ad_id=ad_id, scope_id=scope_id,
            delivery_ids=tuple(d.delivery_id for d in pair_deliveries(evidence, ad_id, scope_id)),
            primary=primary_metric(evidence, ad_id, scope_id, value_per_outcome),
            secondary=secondary_metric(evidence, ad_id, scope_id),
        )
        for scope_id, ad_id in pairs
    ]
