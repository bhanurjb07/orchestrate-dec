"""Request-specific rules the LLM extracts from the question text, each backed by a verbatim quote.

Code never parses the question. The extractor fills CONSTRAINTS_JSON_SCHEMA; Constraints.from_json
turns that into the typed object the allocator and gate use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Quote:
    """The verbatim question text that justifies one constraint value."""
    field: str
    key: str | None
    quote: str


@dataclass(frozen=True)
class AdValue:
    """Per-outcome value for one ad, with the date the terms take effect (None if unstated)."""
    value_usd: float
    effective_on: date | None = None


@dataclass(frozen=True)
class TestPrices:
    """Prices for a proposed test."""
    per_arm_usd: float | None = None
    one_time_fees_usd: float = 0.0


@dataclass(frozen=True)
class Constraints:
    """Extra rules stated only in the question; every field is optional."""
    excluded_scope_ids: tuple[str, ...] = ()
    extra_scope_caps_usd: dict[str, float] = field(default_factory=dict)
    per_ad_value_usd: dict[str, AdValue] = field(default_factory=dict)
    scope_priority: tuple[str, ...] = ()
    test_prices: TestPrices | None = None
    test_result_needed_by: date | None = None
    notes: tuple[Quote, ...] = ()

    def value_per_outcome(self, as_of: date) -> dict[str, float]:
        """Per-ad values whose terms are in effect on as_of (undated terms count as in effect)."""
        return {ad: v.value_usd for ad, v in self.per_ad_value_usd.items()
                if v.effective_on is None or v.effective_on <= as_of}

    def quotes_for(self, field_name: str) -> list[str]:
        """Verbatim quotes recorded for one field."""
        return [q.quote for q in self.notes if q.field == field_name]

    @classmethod
    def from_json(cls, data: dict) -> Constraints:
        """Build Constraints from an object that matches CONSTRAINTS_JSON_SCHEMA."""
        notes: list[Quote] = []

        def quoted(field_name: str, items: list[dict], key: str) -> list[dict]:
            for item in items:
                notes.append(Quote(field_name, item[key], item["quote"]))
            return items

        excluded = quoted("excluded_scope_ids", data.get("excluded_scopes") or [], "scope_id")
        caps = quoted("extra_scope_caps_usd", data.get("scope_caps") or [], "scope_id")
        values = quoted("per_ad_value_usd", data.get("per_ad_values") or [], "ad_id")
        priority = data.get("scope_priority")
        prices = data.get("test_prices")
        needed_by = data.get("test_result_needed_by")
        for name, obj in (("scope_priority", priority), ("test_prices", prices),
                          ("test_result_needed_by", needed_by)):
            if obj:
                notes.append(Quote(name, None, obj["quote"]))
        return cls(
            excluded_scope_ids=tuple(i["scope_id"] for i in excluded),
            extra_scope_caps_usd={i["scope_id"]: float(i["max_usd"]) for i in caps},
            per_ad_value_usd={i["ad_id"]: AdValue(float(i["value_usd"]), _date(i.get("effective_on")))
                              for i in values},
            scope_priority=tuple(priority["scope_ids"]) if priority else (),
            test_prices=TestPrices(prices.get("per_arm_usd"), float(prices.get("one_time_fees_usd") or 0))
            if prices else None,
            test_result_needed_by=_date(needed_by["date"]) if needed_by else None,
            notes=tuple(notes),
        )


def _date(value: str | None) -> date | None:
    """Parse an ISO date or keep None."""
    return date.fromisoformat(value) if value else None


_QUOTE = {"type": "string",
          "description": "Exact words from the question that state this rule, copied verbatim. Never empty."}
_DATE_OR_NULL = {"type": "string", "nullable": True,
                 "description": "ISO date YYYY-MM-DD when the question states one, else null."}


def _object(properties: dict, description: str, nullable: bool = False) -> dict:
    """An object schema where every property is required (nullable where optional)."""
    schema = {"type": "object", "description": description, "properties": properties,
              "required": list(properties)}
    if nullable:
        schema["nullable"] = True
    return schema


# Gemini function-declaration subset: type, properties, required, items, enum, description, nullable.
CONSTRAINTS_JSON_SCHEMA: dict = _object({
    "excluded_scopes": {"type": "array", "items": _object(
        {"scope_id": {"type": "string"}, "quote": _QUOTE},
        "A scope the question says must not be booked in this buy.")},
    "scope_caps": {"type": "array", "items": _object(
        {"scope_id": {"type": "string"},
         "max_usd": {"type": "number", "description": "Cap in USD, 0 or more."},
         "quote": _QUOTE},
        "A spend cap for a scope stated in the question, beyond the recorded caps.")},
    "per_ad_values": {"type": "array", "items": _object(
        {"ad_id": {"type": "string"}, "value_usd": {"type": "number"},
         "effective_on": _DATE_OR_NULL, "quote": _QUOTE},
        "Value per qualifying outcome for one ad, as stated in the question.")},
    "scope_priority": _object(
        {"scope_ids": {"type": "array", "items": {"type": "string"}}, "quote": _QUOTE},
        "Scopes the question says to fill first, in order; null when not stated.", nullable=True),
    "test_prices": _object(
        {"per_arm_usd": {"type": "number", "nullable": True},
         "one_time_fees_usd": {"type": "number", "nullable": True}, "quote": _QUOTE},
        "Prices for a proposed test; null when not stated.", nullable=True),
    "test_result_needed_by": _object(
        {"date": {"type": "string", "description": "ISO date YYYY-MM-DD."}, "quote": _QUOTE},
        "Date by which the test result must be available; null when not stated.", nullable=True),
}, "Rules stated only in the question text. Leave a list empty or an object null when the question "
   "does not state it. Never infer a rule without a verbatim quote.")
