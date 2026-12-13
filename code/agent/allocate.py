"""Reference allocation from the confirmed rules (docs/data_notes.md section 6), with a full trace."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from agent.constraints import Constraints
from agent.data import AdLimit, CaseEvidence, Scope
from agent.metrics import CONFIRMED, PENDING, PairMetrics

FUNDED, NOT_FUNDED = "funded", "not_funded"
TIE = 1e-9


@dataclass(frozen=True)
class AdLimitChoice:
    """The ad limit that applies to one (scope, ad), and why it needs review."""
    max_spend_usd: float  # math.inf when no limit is in force
    limit_id: str | None = None
    flags: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateTrace:
    """Why one (ad, scope) pair was or was not funded, with the numbers used."""
    ad_id: str
    scope_id: str
    status: str
    reason: str
    amount_usd: float = 0.0
    rank: int | None = None
    rank_value: float | None = None
    scope_cap_usd: float | None = None
    scope_room_usd: float | None = None
    ad_limit_usd: float | None = None
    ad_limit_id: str | None = None
    budget_left_usd: float | None = None
    flags: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def needs_review(self) -> bool:
        """True when a hypothesis-level rule or ambiguous record was involved."""
        return any(f in REVIEW_FLAGS for f in self.flags)


REVIEW_FLAGS = {"multiple_ad_limits_in_force", "no_scope_cap_recorded", "tie_break"}


@dataclass(frozen=True)
class Allocation:
    """Reference allocation: amounts in decision order, the remainder and the trace."""
    allocations: list[dict]
    unallocated_budget_usd: float
    trace: list[CandidateTrace] = field(default_factory=list)


# ---------- caps ----------

def effective_ad_limit(evidence: CaseEvidence, scope_id: str, ad_id: str) -> AdLimitChoice:
    """The in-force limit with the latest effective_on; flag when several are in force."""
    in_force = [l for l in evidence.ad_limits.in_force if l.scope_id == scope_id and l.ad_id == ad_id]
    later = [l for l in evidence.ad_limits.future_effective if l.scope_id == scope_id and l.ad_id == ad_id]
    flags, notes = [], []
    if later:
        flags.append("future_ad_limit_known")
        notes += [_limit_note(l) for l in later]
    if not in_force:
        return AdLimitChoice(math.inf, flags=tuple(flags), notes=tuple(notes))
    chosen = max(in_force, key=lambda l: (l.effective_on, l.reported_on, l.limit_id))
    if len(in_force) > 1:
        flags.append("multiple_ad_limits_in_force")
        notes = [_limit_note(l) for l in in_force] + notes
    cap = math.inf if chosen.max_spend_usd is None else chosen.max_spend_usd
    return AdLimitChoice(cap, chosen.limit_id, tuple(flags), tuple(notes))


def _limit_note(limit: AdLimit) -> str:
    """Verbatim reason with the limit's numbers and dates."""
    return (f"{limit.limit_id} (${limit.max_spend_usd}, effective {limit.effective_on}, "
            f"reported {limit.reported_on}): {limit.reason}")


def scope_cap(scope: Scope, constraints: Constraints) -> tuple[float, tuple[str, ...]]:
    """Recorded scope cap, tightened by any cap stated in the request; inf if none recorded."""
    flags = ()
    cap = scope.max_spend_usd
    if cap is None:
        cap, flags = math.inf, ("no_scope_cap_recorded",)
    extra = constraints.extra_scope_caps_usd.get(scope.scope_id)
    return (cap if extra is None else min(cap, extra)), flags


# ---------- ranking ----------

def rank_value(pair: PairMetrics, objective: str) -> float:
    """Sort key for the objective: smaller is better."""
    p = pair.primary
    if objective == "cost_per_outcome":
        return p.value
    spend = p.spend_usd or 0
    if spend <= 0:
        return math.inf
    if objective == "net_value":
        return -(p.value / spend)
    return -((p.qualifying_outcomes or 0) / spend)  # max_confirmed_outcomes: outcomes per $


def _id_number(identifier: str) -> tuple[str, int]:
    """Natural sort key for IDs like scope_29."""
    prefix, _, number = identifier.rpartition("_")
    return (prefix, int(number)) if number.isdigit() else (identifier, 0)


def _secondary_key(pair: PairMetrics) -> float:
    """Better secondary first: lower rate for <=, higher rate for >=."""
    s = pair.secondary
    return s.value if s.operator == "<=" else -s.value


def _screen(pair: PairMetrics, scopes: dict[str, Scope], constraints: Constraints) -> str | None:
    """Reason a pair cannot be a candidate at all, or None."""
    scope = scopes.get(pair.scope_id)
    if scope is None or scope.eligible is not True:
        return "ineligible"
    if pair.scope_id in constraints.excluded_scope_ids:
        return "excluded_by_request"
    if scope_cap(scope, constraints)[0] <= 0:
        return "scope_cap_zero"
    if pair.primary.status != CONFIRMED:
        return "primary_not_confirmed"
    if pair.secondary.status == PENDING:
        return "secondary_pending"
    if pair.secondary.status != CONFIRMED:
        return "secondary_unavailable"
    if pair.secondary.meets_limit is not True:
        return "secondary_fails_limit"
    return None


def _ordered(candidates: list[PairMetrics], objective: str,
             priority: tuple[str, ...]) -> list[tuple[PairMetrics, float, bool]]:
    """Sort candidates by request priority, objective, then the tie-break; mark ties."""
    first = {scope_id: i for i, scope_id in enumerate(priority)}
    keyed = [(p, rank_value(p, objective)) for p in candidates]
    keyed.sort(key=lambda pv: (first.get(pv[0].scope_id, len(first)), pv[1], _secondary_key(pv[0]),
                               _id_number(pv[0].scope_id), _id_number(pv[0].ad_id)))
    tied = set()
    for (a, va), (b, vb) in zip(keyed, keyed[1:]):
        same_tier = first.get(a.scope_id, len(first)) == first.get(b.scope_id, len(first))
        if same_tier and abs(va - vb) <= TIE:
            tied.update({id(a), id(b)})
    return [(p, v, id(p) in tied) for p, v in keyed]


# ---------- allocation ----------

def allocate(evidence: CaseEvidence, pairs: Iterable[PairMetrics],
             constraints: Constraints | None = None) -> Allocation:
    """Fund passing pairs in rank order up to scope cap, ad limit and budget."""
    constraints = constraints or Constraints()
    request = evidence.request
    scopes = {s.scope_id: s for s in evidence.scopes}
    pairs = list(pairs)
    trace: dict[tuple[str, str], CandidateTrace] = {}
    candidates = []
    for pair in pairs:
        reason = _screen(pair, scopes, constraints)
        if reason:
            trace[(pair.ad_id, pair.scope_id)] = CandidateTrace(pair.ad_id, pair.scope_id, NOT_FUNDED, reason)
        else:
            candidates.append(pair)

    budget_left, used = request.budget_usd, {}
    allocations = []
    for rank, (pair, value, tied) in enumerate(_ordered(candidates, request.objective,
                                                        constraints.scope_priority), start=1):
        cap, cap_flags = scope_cap(scopes[pair.scope_id], constraints)
        room = cap - used.get(pair.scope_id, 0.0)
        limit = effective_ad_limit(evidence, pair.scope_id, pair.ad_id)
        amount = round(max(0.0, min(room, limit.max_spend_usd, budget_left)), 2)
        entry = CandidateTrace(
            pair.ad_id, pair.scope_id, FUNDED if amount > 0 else NOT_FUNDED,
            _fill_reason(amount, room, limit.max_spend_usd, budget_left),
            amount, rank, value, _finite(cap), _finite(room), _finite(limit.max_spend_usd),
            limit.limit_id, round(budget_left, 2),
            cap_flags + limit.flags + (("tie_break",) if tied else ()), limit.notes)
        trace[(pair.ad_id, pair.scope_id)] = entry
        if amount > 0:
            allocations.append({"ad_variant_id": pair.ad_id, "scope": {"scope_id": pair.scope_id},
                                "allocation_usd": amount})
            used[pair.scope_id] = used.get(pair.scope_id, 0.0) + amount
            budget_left -= amount
    ordered_trace = [trace[(p.ad_id, p.scope_id)] for p in pairs]
    ordered_trace.sort(key=lambda t: (t.rank is None, t.rank or 0))
    return Allocation(allocations, round(request.budget_usd - sum(a["allocation_usd"] for a in allocations), 2),
                      ordered_trace)


def _fill_reason(amount: float, room: float, ad_limit: float, budget_left: float) -> str:
    """Which bound decided the amount (funded) or blocked it (not funded)."""
    if amount <= 0:
        if budget_left <= 0:
            return "budget_exhausted"
        return "scope_full" if room <= 0 else "ad_limit_binding"
    smallest = min(room, ad_limit, budget_left)
    if smallest == ad_limit and ad_limit < room:
        return "ad_limit_binding"
    if smallest == budget_left and budget_left < room:
        return "budget_binding"
    return "scope_cap_binding"


def _finite(value: float) -> float | None:
    """None for an unbounded cap, else the value rounded to cents."""
    return None if math.isinf(value) else round(value, 2)
