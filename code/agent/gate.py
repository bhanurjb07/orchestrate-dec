"""Plan gate: hard checks on a proposed plan, plus a diff against the reference allocation.

The gate never edits the plan and never returns the reference plan, only violations and diffs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from agent.allocate import allocate, effective_ad_limit, scope_cap
from agent.constraints import Constraints
from agent.data import CaseEvidence, Dataset
from agent.metrics import CONFIRMED, PairMetrics
from agent.plan import COLUMNS, Plan
from agent.validate import Context, check_row, is_number

TOLERANCE = 0.01
VALUE_TOLERANCE = 0.005


@dataclass(frozen=True)
class Violation:
    """One hard failure; any violation rejects the plan."""
    code: str
    message: str
    ad_id: str | None = None
    scope_id: str | None = None


@dataclass(frozen=True)
class AllocationDiff:
    """Plan amount vs reference amount for one (ad, scope), with the reference reason."""
    ad_id: str
    scope_id: str
    plan_usd: float
    reference_usd: float
    reference_status: str | None
    reference_reason: str | None


@dataclass(frozen=True)
class GateResult:
    """Accepted only when there are no violations; diffs are informational."""
    accepted: bool
    violations: tuple[Violation, ...]
    diff: tuple[AllocationDiff, ...]


@lru_cache(maxsize=1)
def _default_context() -> Context:
    """Validator context for the default dataset, built once."""
    return Context(Dataset())


def check_plan(plan: Plan, evidence: CaseEvidence, pairs: Iterable[PairMetrics],
               constraints: Constraints | None = None, context: Context | None = None) -> GateResult:
    """Run every hard check and diff the allocations against allocate()."""
    constraints = constraints or Constraints()
    pairs = list(pairs)
    by_pair = {(p.ad_id, p.scope_id): p for p in pairs}
    violations = _contract(plan, evidence, context or _default_context())
    violations += _budget(plan, evidence)
    totals = _pair_totals(plan.allocations)
    violations += _scopes(totals, evidence, constraints)
    violations += _funded_pairs(totals, by_pair, evidence)
    violations += _metrics(plan.decision_metrics, by_pair)
    reference = allocate(evidence, pairs, constraints)
    return GateResult(not violations, tuple(violations), tuple(_diff(totals, reference)))


def _contract(plan: Plan, evidence: CaseEvidence, context: Context) -> list[Violation]:
    """Output-contract errors from the validator, for this case's row."""
    if plan.case_id != evidence.request.case_id:
        return [Violation("case_mismatch", f"plan {plan.case_id} checked against {evidence.request.case_id}")]
    row = dict(zip(COLUMNS, plan.to_row()))
    return [Violation("contract", error) for error in check_row(row, evidence.request, context)]


def _budget(plan: Plan, evidence: CaseEvidence) -> list[Violation]:
    """Total spend within budget and unallocated equal to the remainder."""
    budget = evidence.request.budget_usd
    spent = sum(a["allocation_usd"] for a in plan.allocations if is_number(a.get("allocation_usd")))
    out = []
    if spent > budget + TOLERANCE:
        out.append(Violation("over_budget", f"allocations {spent} exceed budget {budget}"))
    if not is_number(plan.unallocated_budget_usd) or abs(budget - spent - plan.unallocated_budget_usd) > TOLERANCE:
        out.append(Violation("unallocated_mismatch",
                             f"unallocated {plan.unallocated_budget_usd} != {budget} - {spent}"))
    return out


def _pair_totals(allocations: list[dict]) -> dict[tuple[str, str], float]:
    """Total allocation per (ad, scope)."""
    totals: dict[tuple[str, str], float] = {}
    for a in allocations:
        scope = a.get("scope") if isinstance(a.get("scope"), dict) else {}
        if a.get("ad_variant_id") and scope.get("scope_id") and is_number(a.get("allocation_usd")):
            key = (a["ad_variant_id"], scope["scope_id"])
            totals[key] = totals.get(key, 0.0) + a["allocation_usd"]
    return totals


def _scopes(totals: dict, evidence: CaseEvidence, constraints: Constraints) -> list[Violation]:
    """Funded scopes are this case's, eligible, not excluded, and within their caps."""
    scopes = {s.scope_id: s for s in evidence.scopes}
    per_scope: dict[str, float] = {}
    for (_, scope_id), amount in totals.items():
        per_scope[scope_id] = per_scope.get(scope_id, 0.0) + amount
    out = []
    for scope_id, amount in per_scope.items():
        if amount <= 0:
            continue
        scope = scopes.get(scope_id)
        if scope is None or scope.eligible is not True:
            out.append(Violation("ineligible_scope", f"{scope_id} is not an eligible scope of this case",
                                 scope_id=scope_id))
            continue
        if scope_id in constraints.excluded_scope_ids:
            out.append(Violation("excluded_scope", f"{scope_id} is excluded by the request", scope_id=scope_id))
        cap, _ = scope_cap(scope, constraints)
        if cap <= 0:
            out.append(Violation("zero_cap_scope", f"{scope_id} has a $0 cap", scope_id=scope_id))
        elif amount > cap + TOLERANCE:
            out.append(Violation("scope_cap_exceeded", f"{scope_id}: {amount} > cap {cap}", scope_id=scope_id))
    return out


def _funded_pairs(totals: dict, by_pair: dict[tuple[str, str], PairMetrics],
                  evidence: CaseEvidence) -> list[Violation]:
    """Each funded pair has metrics, a confirmed primary, a passing secondary, and fits its ad limit."""
    out = []
    for (ad_id, scope_id), amount in totals.items():
        if amount <= 0:
            continue
        pair = by_pair.get((ad_id, scope_id))
        if pair is None:
            out.append(Violation("unmeasured_pair", f"{ad_id} has no delivery in eligible {scope_id}",
                                 ad_id, scope_id))
            continue
        if pair.primary.status != CONFIRMED:
            out.append(Violation("primary_not_confirmed", f"primary is {pair.primary.status}", ad_id, scope_id))
        if pair.secondary.status != CONFIRMED:
            out.append(Violation("secondary_not_confirmed", f"secondary is {pair.secondary.status}",
                                 ad_id, scope_id))
        elif pair.secondary.meets_limit is not True:
            out.append(Violation("secondary_fails_limit",
                                 f"{pair.secondary.value} {pair.secondary.operator} {pair.secondary.limit} fails",
                                 ad_id, scope_id))
        limit = effective_ad_limit(evidence, scope_id, ad_id)
        if not math.isinf(limit.max_spend_usd) and amount > limit.max_spend_usd + TOLERANCE:
            out.append(Violation("ad_limit_exceeded", f"{amount} > {limit.limit_id} ${limit.max_spend_usd}",
                                 ad_id, scope_id))
    return out


def _metrics(entries: list[dict], by_pair: dict[tuple[str, str], PairMetrics]) -> list[Violation]:
    """decision_metrics values and statuses equal the metric engine's."""
    out = []
    for entry in entries:
        scope = entry.get("scope") if isinstance(entry.get("scope"), dict) else {}
        key = (entry.get("ad_variant_id"), scope.get("scope_id"))
        pair = by_pair.get(key)
        if pair is None:
            out.append(Violation("metric_unknown_pair", "no eligible delivery for this metric row", *key))
            continue
        expected = pair.to_json()
        for block in ("primary", "secondary"):
            fields = ("value", "status") + (("meets_limit",) if block == "secondary" else ())
            got = entry.get(block) if isinstance(entry.get(block), dict) else {}
            for name in fields:
                if not _same(got.get(name), expected[block][name]):
                    out.append(Violation("metric_mismatch",
                                         f"{block}.{name}: plan={got.get(name)!r} engine={expected[block][name]!r}",
                                         *key))
    return out


def _same(a, b) -> bool:
    """Equal, with tolerance for numbers (bools compared exactly)."""
    if isinstance(a, bool) or isinstance(b, bool) or not (is_number(a) and is_number(b)):
        return a == b
    return abs(a - b) <= VALUE_TOLERANCE


def _diff(totals: dict, reference) -> list[AllocationDiff]:
    """Pairs whose plan amount differs from the reference amount."""
    ref_amounts = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"]
                   for a in reference.allocations}
    traces = {(t.ad_id, t.scope_id): t for t in reference.trace}
    out = []
    for key in sorted(totals.keys() | ref_amounts.keys()):
        plan_usd, ref_usd = totals.get(key, 0.0), ref_amounts.get(key, 0.0)
        if abs(plan_usd - ref_usd) > TOLERANCE:
            t = traces.get(key)
            out.append(AllocationDiff(key[0], key[1], plan_usd, ref_usd,
                                      t.status if t else None, t.reason if t else None))
    return out
