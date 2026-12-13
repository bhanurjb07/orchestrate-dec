"""The campaign plan: one output.csv row, its CSV encoding, and its JSON Schema.

The format is documented in docs/output_format.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable

from agent.metrics import PairMetrics

COLUMNS = ("case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale")
JSON_FIELDS = ("allocations", "decision_metrics", "creative_recommendations", "comparisons",
               "evidence_refs")
METRIC_STATUSES = ("confirmed", "pending", "unavailable", "partial_window", "projected")
COMPARISON_STATUSES = ("analyzed", "proposed")


@dataclass
class Plan:
    """One campaign plan; JSON fields are lists of dicts."""
    case_id: str
    allocations: list[dict] = field(default_factory=list)
    unallocated_budget_usd: float = 0
    decision_metrics: list[dict] = field(default_factory=list)
    creative_recommendations: list[dict] = field(default_factory=list)
    comparisons: list[dict] = field(default_factory=list)
    evidence_refs: list[dict] = field(default_factory=list)
    rationale: str = ""

    def to_row(self) -> list[str]:
        """Return the 8 CSV cells in COLUMNS order."""
        allocations = [{**a, "allocation_usd": money(a["allocation_usd"])}
                       if "allocation_usd" in a else a for a in self.allocations]
        return [
            self.case_id,
            dump(allocations),
            json.dumps(money(self.unallocated_budget_usd)),
            dump(self.decision_metrics),
            dump(self.creative_recommendations),
            dump(self.comparisons),
            dump(self.evidence_refs),
            self.rationale,
        ]

    @classmethod
    def from_row(cls, row: dict[str, str] | list[str]) -> Plan:
        """Parse a CSV row (dict by column name, or list in COLUMNS order) into a Plan."""
        cells = dict(zip(COLUMNS, row)) if isinstance(row, list) else row
        return cls(
            case_id=cells["case_id"],
            allocations=json.loads(cells["allocations_json"]),
            unallocated_budget_usd=money(json.loads(cells["unallocated_budget_usd"])),
            decision_metrics=json.loads(cells["decision_metrics_json"]),
            creative_recommendations=json.loads(cells["creative_recommendations_json"]),
            comparisons=json.loads(cells["comparisons_json"]),
            evidence_refs=json.loads(cells["evidence_refs_json"]),
            rationale=cells["rationale"],
        )


def dump(items: list[dict]) -> str:
    """Compact single-line JSON, UTF-8 characters kept as is."""
    return json.dumps(items, separators=(",", ":"), ensure_ascii=False)


def money(amount: float | int) -> float | int:
    """Whole-dollar amounts as int; anything else unchanged."""
    if isinstance(amount, float) and amount.is_integer():
        return int(amount)
    return amount


def decision_metrics_from(pairs: Iterable[PairMetrics], rate_counts: bool = False) -> list[dict]:
    """Turn metrics.pair_metrics output into decision_metrics_json entries."""
    return [p.to_json(rate_counts=rate_counts) for p in pairs]


# ---------- JSON Schema ----------
# Kept inside the subset Gemini accepts: type, properties, required, items, enum, description,
# nullable. Cross-field rules (analyzed vs proposed) are stated in descriptions and enforced by
# agent/validate.py, not by the schema.

_STR = {"type": "string"}
_NUM = {"type": "number"}
_STR_LIST = {"type": "array", "items": _STR}
_SCOPE = {"type": "object", "properties": {"scope_id": _STR}, "required": ["scope_id"]}


def _nullable(type_name: str, description: str | None = None) -> dict:
    """A nullable scalar schema."""
    schema = {"type": type_name, "nullable": True}
    if description:
        schema["description"] = description
    return schema


def _metric(name_desc: str, extra: dict | None = None, required: tuple[str, ...] = ()) -> dict:
    """Schema for a primary/secondary metric block."""
    props = {"name": {**_STR, "description": name_desc},
             "value": _nullable("number", "null when pending or unavailable"),
             "unit": _STR,
             "status": {"type": "string", "enum": list(METRIC_STATUSES)}, **(extra or {})}
    return {"type": "object", "properties": props,
            "required": ["name", "value", "unit", "status", *required]}


PLAN_JSON_SCHEMA: dict = {
    "type": "object",
    "description": "One campaign plan, i.e. one output.csv row.",
    "properties": {
        "case_id": _STR,
        "allocations": {"type": "array", "items": {
            "type": "object",
            "properties": {"ad_variant_id": _STR, "scope": _SCOPE,
                           "allocation_usd": {"type": "number", "description": "USD, 0 or more."}},
            "required": ["ad_variant_id", "scope", "allocation_usd"]}},
        "unallocated_budget_usd": {"type": "number",
                                   "description": "budget_usd minus the sum of allocations; 0 or more."},
        "decision_metrics": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "ad_variant_id": _STR, "scope": _SCOPE,
                "spend_usd": _nullable("number"), "qualifying_outcomes": _nullable("integer"),
                "primary": _metric("the request objective"),
                "secondary": _metric("the request secondary_metric", {
                    "operator": {"type": "string", "enum": ["<=", ">="]}, "limit": _NUM,
                    "meets_limit": _nullable("boolean", "null when the secondary is not confirmed"),
                    "numerator": _nullable("integer"), "denominator": _nullable("integer"),
                }, required=("operator", "limit", "meets_limit")),
            },
            "required": ["ad_variant_id", "scope", "primary", "secondary"]}},
        "creative_recommendations": {"type": "array", "items": {
            "type": "object",
            "properties": {"ad_variant_id": _nullable("string", "null for a new idea with no base ad"),
                           "element": _STR, "proposed_change": _STR, "reference": _STR,
                           "reason": _STR, "source_id": _STR},
            "required": ["ad_variant_id", "element", "proposed_change"]}},
        "comparisons": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": list(COMPARISON_STATUSES)},
                "comparison_id": _nullable("string", "the ab_tests comparison_id when analyzed; null when proposed"),
                "arms": {**_STR_LIST, "description": "recorded arm IDs when analyzed; short names when proposed"},
                "varied": _STR_LIST, "held_fixed": _STR_LIST,
                "finding": {**_STR, "description": "required when analyzed"},
                "decision_rule": {**_STR, "description": "required when proposed"},
                "estimated_cost_usd": _nullable("number"), "available_for_test_usd": _nullable("number"),
                "fits_budget": _nullable("boolean"),
                "fits_deadline": _nullable("boolean", "only when the request gives a result deadline"),
                "sample_size_per_arm": _nullable("integer"),
                "expected_result_date": _nullable("string", "ISO date YYYY-MM-DD"),
            },
            "required": ["status", "comparison_id", "arms", "varied", "held_fixed"]}},
        "evidence_refs": {"type": "array", "items": {
            "type": "object", "properties": {"source_id": _STR, "detail": _STR},
            "required": ["source_id", "detail"]}},
        "rationale": {"type": "string", "description": "Non-empty."},
    },
    "required": ["case_id", "allocations", "unallocated_budget_usd", "decision_metrics",
                 "creative_recommendations", "comparisons", "evidence_refs", "rationale"],
}
