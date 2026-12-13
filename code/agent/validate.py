"""Validate an output.csv against the output contract (format and references, not decision quality).

Usage (from code/): python -m agent.validate ../output.csv --requests ../dataset/marketing_requests.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from agent.data import DEFAULT_DATASET, Dataset, Request
from agent.plan import COLUMNS, COMPARISON_STATUSES, METRIC_STATUSES
from agent.writer import TEMPLATE, request_order, template_header

FILE = "<file>"  # key for errors that belong to the whole file
TOLERANCE = 0.01


class Context:
    """Dataset lookups shared by every row check."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self.dates = dataset.record_dates()
        self.arms = {cid: {a.arm_id for a in arms} for cid, arms in dataset.comparisons().items()}


def is_number(value) -> bool:
    """True for JSON numbers (bools excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_json_cells(row: dict[str, str]) -> tuple[dict[str, list], list[str]]:
    """Parse every _json cell; each must be an array of objects."""
    parsed, errors = {}, []
    for column in (c for c in COLUMNS if c.endswith("_json")):
        try:
            value = json.loads(row[column])
        except (json.JSONDecodeError, TypeError) as err:
            errors.append(f"{column}: not valid JSON ({err})")
            continue
        if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
            errors.append(f"{column}: must be a JSON array of objects")
            continue
        parsed[column] = value
    return parsed, errors


def check_allocations(items: list[dict], case_id: str, ctx: Context) -> list[str]:
    """Allocation keys, amounts, and that ad and scope exist and the scope is this case's."""
    errors = []
    for i, a in enumerate(items):
        where = f"allocations_json[{i}]"
        scope_id = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
        if not a.get("ad_variant_id") or not scope_id or "allocation_usd" not in a:
            errors.append(f"{where}: needs ad_variant_id, scope.scope_id and allocation_usd")
            continue
        if not is_number(a["allocation_usd"]) or a["allocation_usd"] < 0:
            errors.append(f"{where}: allocation_usd must be a number >= 0")
        if a["ad_variant_id"] not in ctx.dataset.ads:
            errors.append(f"{where}: unknown ad {a['ad_variant_id']}")
        scope = ctx.dataset.scopes.get(scope_id)
        if scope is None:
            errors.append(f"{where}: unknown scope {scope_id}")
        elif scope.case_id != case_id:
            errors.append(f"{where}: scope {scope_id} belongs to {scope.case_id}, not {case_id}")
    return errors


def check_budget(cell: str, allocations: list[dict], request: Request) -> list[str]:
    """unallocated_budget_usd is >= 0 and equals budget minus allocations."""
    try:
        unallocated = float(cell)
    except ValueError:
        return [f"unallocated_budget_usd: not a number ({cell!r})"]
    errors = [] if unallocated >= 0 else ["unallocated_budget_usd: negative"]
    spent = sum(a["allocation_usd"] for a in allocations if is_number(a.get("allocation_usd")))
    if abs(request.budget_usd - spent - unallocated) > TOLERANCE:
        errors.append(f"unallocated_budget_usd: {unallocated} != budget {request.budget_usd} "
                      f"- allocations {spent}")
    return errors


def check_metrics(items: list[dict], request: Request) -> list[str]:
    """Statuses allowed, meets_limit tri-state, operator and limit equal to the request."""
    errors = []
    for i, m in enumerate(items):
        where = f"decision_metrics_json[{i}]"
        primary, secondary = m.get("primary"), m.get("secondary")
        if not isinstance(primary, dict) or not isinstance(secondary, dict):
            errors.append(f"{where}: needs primary and secondary objects")
            continue
        for name, block in (("primary", primary), ("secondary", secondary)):
            if block.get("status") not in METRIC_STATUSES:
                errors.append(f"{where}.{name}.status: {block.get('status')!r} not in {METRIC_STATUSES}")
        if "meets_limit" not in secondary or secondary["meets_limit"] not in (True, False, None):
            errors.append(f"{where}.secondary.meets_limit: must be true, false or null")
        if secondary.get("operator") != request.secondary_operator:
            errors.append(f"{where}.secondary.operator: {secondary.get('operator')!r} != request "
                          f"{request.secondary_operator!r}")
        limit = secondary.get("limit")
        if not is_number(limit) or abs(limit - request.secondary_limit_pct) > 1e-9:
            errors.append(f"{where}.secondary.limit: {limit!r} != request {request.secondary_limit_pct}")
    return errors


def check_comparisons(items: list[dict], ctx: Context) -> list[str]:
    """Analyzed tests cite real comparison and arm IDs; proposed ones have a null ID and a rule."""
    errors = []
    for i, c in enumerate(items):
        where = f"comparisons_json[{i}]"
        status = c.get("status")
        for key in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(key), list) or not all(isinstance(x, str) for x in c[key]):
                errors.append(f"{where}.{key}: must be a list of strings")
        if status == "analyzed":
            arms = ctx.arms.get(c.get("comparison_id"))
            if arms is None:
                errors.append(f"{where}: unknown comparison_id {c.get('comparison_id')!r}")
            else:
                unknown = [a for a in c.get("arms") or [] if a not in arms]
                if unknown:
                    errors.append(f"{where}: arms {unknown} not in {c['comparison_id']}")
        elif status == "proposed":
            if c.get("comparison_id") is not None:
                errors.append(f"{where}: proposed comparison must have comparison_id null")
            if not isinstance(c.get("decision_rule"), str) or not c["decision_rule"].strip():
                errors.append(f"{where}: proposed comparison needs a decision_rule")
        else:
            errors.append(f"{where}.status: {status!r} not in {COMPARISON_STATUSES}")
    return errors


def check_evidence(items: list[dict], as_of: date, ctx: Context) -> list[str]:
    """Every source_id exists and, where dated, is dated on or before as_of."""
    errors = []
    for i, ref in enumerate(items):
        where = f"evidence_refs_json[{i}]"
        source = ref.get("source_id")
        if not isinstance(source, str) or not source:
            errors.append(f"{where}: missing source_id")
        elif source not in ctx.dates:
            errors.append(f"{where}: unknown source_id {source}")
        elif ctx.dates[source] is not None and ctx.dates[source] > as_of:
            errors.append(f"{where}: {source} is dated {ctx.dates[source]}, after as_of {as_of}")
    return errors


def check_row(row: dict[str, str], request: Request, ctx: Context) -> list[str]:
    """All per-row checks for one case."""
    parsed, errors = parse_json_cells(row)
    if "allocations_json" in parsed:
        errors += check_allocations(parsed["allocations_json"], request.case_id, ctx)
        errors += check_budget(row["unallocated_budget_usd"], parsed["allocations_json"], request)
    if "decision_metrics_json" in parsed:
        errors += check_metrics(parsed["decision_metrics_json"], request)
    if "comparisons_json" in parsed:
        errors += check_comparisons(parsed["comparisons_json"], ctx)
    if "evidence_refs_json" in parsed:
        errors += check_evidence(parsed["evidence_refs_json"], request.as_of, ctx)
    if not (row.get("rationale") or "").strip():
        errors.append("rationale: empty")
    return errors


def validate(output: Path | str, requests: Path | str, dataset: Dataset | None = None,
             template: Path = TEMPLATE) -> dict[str, list[str]]:
    """Return {case_id or '<file>': [errors]}; an empty dict means the file is valid."""
    dataset = dataset or Dataset()
    ctx, errors = Context(dataset), {}
    with open(output, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        records = list(reader)
    expected = template_header(template)
    if header != expected:
        errors[FILE] = [f"header {header} != template {expected}"]
        return errors
    order = request_order(Path(requests))
    seen: dict[str, int] = {}
    for line, cells in enumerate(records, start=2):
        if len(cells) != len(expected):
            errors.setdefault(FILE, []).append(f"record {line}: {len(cells)} cells, expected {len(expected)}")
            continue
        row = dict(zip(expected, cells))
        case_id = row["case_id"]
        seen[case_id] = seen.get(case_id, 0) + 1
        if case_id not in order or case_id not in dataset.requests:
            errors.setdefault(case_id, []).append("case_id not in the request file")
            continue
        problems = check_row(row, dataset.requests[case_id], ctx)
        if problems:
            errors.setdefault(case_id, []).extend(problems)
    for case_id, count in seen.items():
        if count > 1:
            errors.setdefault(case_id, []).append(f"{count} rows for this case_id")
    for case_id in order:
        if case_id not in seen:
            errors.setdefault(case_id, []).append("no row for this case_id")
    return errors


def main() -> int:
    """CLI entry point; exit code 1 when any error is found."""
    parser = argparse.ArgumentParser(description="Validate output.csv against the output contract.")
    parser.add_argument("output")
    parser.add_argument("--requests", default=str(DEFAULT_DATASET / "marketing_requests.csv"))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = parser.parse_args()
    errors = validate(args.output, args.requests, Dataset(args.dataset),
                      template=Path(args.dataset) / "output.csv")
    rows = len(request_order(Path(args.requests)))
    if not errors:
        print(f"OK: {args.output} is valid ({rows} requests, 0 errors)")
        return 0
    total = sum(len(v) for v in errors.values())
    print(f"INVALID: {total} errors in {len(errors)} cases")
    for case_id, problems in errors.items():
        for problem in problems:
            print(f"{case_id}: {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
