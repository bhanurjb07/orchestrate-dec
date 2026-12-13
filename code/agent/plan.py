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


# ---------- JSON Schema (plain, model-agnostic) ----------

_STR = {"type": "string"}
_NUM = {"type": "number"}
_STR_LIST = {"type": "array", "items": _STR}
_SCOPE = {"type": "object", "properties": {"scope_id": _STR}, "required": ["scope_id"],
          "additionalProperties": False}


def _metric(name_desc: str, extra: dict | None = None, required: tuple[str, ...] = ()) -> dict:
    """Schema for a primary/secondary metric block."""
    props = {"name": {**_STR, "description": name_desc},
             "value": {"type": ["number", "null"]},
             "unit": _STR,
             "status": {"enum": list(METRIC_STATUSES)}, **(extra or {})}
    return {"type": "object", "properties": props,
            "required": ["name", "value", "unit", "status", *required],
            "additionalProperties": True}


PLAN_JSON_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Campaign plan (one output.csv row)",
    "type": "object",
    "properties": {
        "case_id": _STR,
        "allocations": {"type": "array", "items": {
            "type": "object",
            "properties": {"ad_variant_id": _STR, "scope": _SCOPE,
                           "allocation_usd": {"type": "number", "minimum": 0}},
            "required": ["ad_variant_id", "scope", "allocation_usd"],
            "additionalProperties": False}},
        "unallocated_budget_usd": {"type": "number", "minimum": 0},
        "decision_metrics": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "ad_variant_id": _STR, "scope": _SCOPE,
                "spend_usd": _NUM, "qualifying_outcomes": {"type": ["integer", "null"]},
                "primary": _metric("the request objective"),
                "secondary": _metric("the request secondary_metric", {
                    "operator": {"enum": ["<=", ">="]}, "limit": _NUM,
                    "meets_limit": {"type": ["boolean", "null"]},
                    "numerator": {"type": ["integer", "null"]},
                    "denominator": {"type": ["integer", "null"]},
                }, required=("operator", "limit", "meets_limit")),
            },
            "required": ["ad_variant_id", "scope", "primary", "secondary"],
            "additionalProperties": True}},
        "creative_recommendations": {"type": "array", "items": {
            "type": "object",
            "properties": {"ad_variant_id": {"type": ["string", "null"]}, "element": _STR,
                           "proposed_change": _STR, "reference": _STR, "reason": _STR,
                           "source_id": _STR},
            "required": ["ad_variant_id", "element", "proposed_change"],
            "additionalProperties": False}},
        "comparisons": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "status": {"enum": list(COMPARISON_STATUSES)},
                "comparison_id": {"type": ["string", "null"]},
                "arms": _STR_LIST, "varied": _STR_LIST, "held_fixed": _STR_LIST,
                "finding": _STR, "decision_rule": _STR,
                "estimated_cost_usd": _NUM, "available_for_test_usd": _NUM,
                "fits_budget": {"type": "boolean"}, "fits_deadline": {"type": "boolean"},
            },
            "required": ["status", "comparison_id", "arms", "varied", "held_fixed"],
            "allOf": [
                {"if": {"properties": {"status": {"const": "analyzed"}}},
                 "then": {"required": ["finding"], "properties": {"comparison_id": _STR}}},
                {"if": {"properties": {"status": {"const": "proposed"}}},
                 "then": {"required": ["decision_rule"],
                          "properties": {"comparison_id": {"type": "null"}}}},
            ],
            "additionalProperties": True}},
        "evidence_refs": {"type": "array", "items": {
            "type": "object", "properties": {"source_id": _STR, "detail": _STR},
            "required": ["source_id", "detail"], "additionalProperties": False}},
        "rationale": {"type": "string", "minLength": 1},
    },
    "required": ["case_id", "allocations", "unallocated_budget_usd", "decision_metrics",
                 "creative_recommendations", "comparisons", "evidence_refs", "rationale"],
    "additionalProperties": False,
}
