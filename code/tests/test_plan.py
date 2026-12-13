"""Tests for the output contract: plan.py, writer.py and validate.py."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import DEFAULT_DATASET, Dataset  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402
from agent.plan import COLUMNS, Plan, decision_metrics_from  # noqa: E402
from agent.validate import validate  # noqa: E402
from agent.writer import write_output  # noqa: E402

SAMPLE_OUTPUT = DEFAULT_DATASET / "sample_output.csv"
SAMPLE_REQUESTS = DEFAULT_DATASET / "sample_marketing_requests.csv"
needs_data = pytest.mark.skipif(not SAMPLE_OUTPUT.exists(), reason="dataset/ missing")


def test_round_trip_plan_row_plan() -> None:
    plan = Plan(
        case_id="case_x",
        allocations=[{"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 55.0}],
        unallocated_budget_usd=15.0,
        decision_metrics=[{"primary": {"name": "cost_per_outcome", "value": 6.0}}],
        comparisons=[{"status": "proposed", "comparison_id": None, "decision_rule": "Switch if…"}],
        evidence_refs=[{"source_id": "ad_1", "detail": "“Order ahead” – café"}],
        rationale="Short, with a comma.",
    )
    row = plan.to_row()
    assert row[1] == '[{"ad_variant_id":"ad_1","scope":{"scope_id":"scope_1"},"allocation_usd":55}]'
    assert row[2] == "15" and '"value":6.0' in row[3] and "“Order ahead” – café" in row[6]
    assert all("\n" not in cell for cell in row[1:7])
    back = Plan.from_row(row)
    assert back.to_row() == row
    assert back.unallocated_budget_usd == 15 and back.allocations[0]["allocation_usd"] == 55


def test_non_whole_amounts_stay_float() -> None:
    row = Plan("case_x", unallocated_budget_usd=12.5, rationale="r").to_row()
    assert row[2] == "12.5" and row[1] == "[]"


# ---------- integration with the real dataset ----------

@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """Load the real dataset once."""
    return Dataset()


@pytest.fixture(scope="module")
def sample_rows() -> list[dict[str, str]]:
    """sample_output.csv as dict rows."""
    with open(SAMPLE_OUTPUT, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]], header=COLUMNS) -> Path:
    """Write dict rows as a CSV file for the validator."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[r[c] for c in COLUMNS] for r in rows])
    return path


@needs_data
def test_sample_output_has_zero_errors(dataset: Dataset) -> None:
    assert validate(SAMPLE_OUTPUT, SAMPLE_REQUESTS, dataset) == {}


@needs_data
def test_writer_header_order_and_validity(tmp_path: Path, dataset: Dataset, sample_rows) -> None:
    plans = [Plan.from_row(r) for r in reversed(sample_rows)]  # writer must restore request order
    out = write_output(plans, tmp_path / "output.csv", requests=SAMPLE_REQUESTS)
    raw = out.read_bytes()
    with open(DEFAULT_DATASET / "output.csv", encoding="utf-8", newline="") as f:
        template_header = f.readline().rstrip("\r\n")
    assert raw.decode("utf-8").split("\n")[0] == template_header
    assert b"\r\n" not in raw
    with open(out, encoding="utf-8", newline="") as f:
        written = [r["case_id"] for r in csv.DictReader(f)]
    with open(SAMPLE_REQUESTS, encoding="utf-8", newline="") as f:
        assert written == [r["case_id"] for r in csv.DictReader(f)]
    assert validate(out, SAMPLE_REQUESTS, dataset) == {}


@needs_data
def test_writer_rejects_missing_plans(tmp_path: Path, sample_rows) -> None:
    with pytest.raises(ValueError, match="missing"):
        write_output([Plan.from_row(sample_rows[0])], tmp_path / "o.csv", requests=SAMPLE_REQUESTS)


@needs_data
def test_decision_metrics_from_matches_sample(dataset: Dataset, sample_rows) -> None:
    row = next(r for r in sample_rows if r["case_id"] == "case_03")
    ours = decision_metrics_from(pair_metrics(dataset.case_evidence("case_03")))
    expected = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(row["decision_metrics_json"])}
    for m in ours:
        sample = expected[(m["ad_variant_id"], m["scope"]["scope_id"])]
        assert m["primary"] == sample["primary"] and type(m["primary"]["value"]) is int
        assert m["secondary"] == sample["secondary"]
        assert (m["spend_usd"], m["qualifying_outcomes"]) == (sample["spend_usd"], sample["qualifying_outcomes"])


def mutate(row: dict[str, str], column: str, change) -> dict[str, str]:
    """Copy a row and change one JSON column with a function on the parsed array."""
    value = json.loads(row[column])
    change(value)
    return {**row, column: json.dumps(value)}


BROKEN = [
    ("bad json", lambda r: {**r, "comparisons_json": "[{not json"}, "comparisons_json: not valid JSON"),
    ("not an array", lambda r: {**r, "evidence_refs_json": '{"source_id": "case_01"}'},
     "evidence_refs_json: must be a JSON array of objects"),
    ("foreign scope", lambda r: mutate(r, "allocations_json",
                                       lambda a: a[0]["scope"].update(scope_id="scope_76")),
     "belongs to case_03"),
    ("negative amount", lambda r: mutate(r, "allocations_json", lambda a: a[0].update(allocation_usd=-5)),
     "allocation_usd must be a number >= 0"),
    ("budget gap", lambda r: {**r, "unallocated_budget_usd": "20"}, "unallocated_budget_usd: 20.0 != budget"),
    ("bad status", lambda r: mutate(r, "decision_metrics_json",
                                    lambda m: m[0]["primary"].update(status="final")), "primary.status"),
    ("meets_limit string", lambda r: mutate(r, "decision_metrics_json",
                                            lambda m: m[0]["secondary"].update(meets_limit="yes")),
     "meets_limit: must be true, false or null"),
    ("operator", lambda r: mutate(r, "decision_metrics_json",
                                  lambda m: m[0]["secondary"].update(operator=">=")), "secondary.operator"),
    ("limit", lambda r: mutate(r, "decision_metrics_json",
                               lambda m: m[0]["secondary"].update(limit=12)), "secondary.limit"),
    ("unknown arm", lambda r: mutate(r, "comparisons_json", lambda c: c[0].update(arms=["arm_01", "arm_09"])),
     "arms ['arm_09'] not in ab-test_01"),
    ("proposed with id", lambda r: mutate(r, "comparisons_json", lambda c: c[1].update(comparison_id="ab-test_01")),
     "proposed comparison must have comparison_id null"),
    ("after cutoff", lambda r: mutate(r, "evidence_refs_json",
                                      lambda e: e.append({"source_id": "secondary-report_05", "detail": "x"})),
     "secondary-report_05 is dated 2026-06-08, after as_of 2026-06-05"),
    ("unknown source", lambda r: mutate(r, "evidence_refs_json",
                                        lambda e: e.append({"source_id": "report_999", "detail": "x"})),
     "unknown source_id report_999"),
    ("empty rationale", lambda r: {**r, "rationale": "  "}, "rationale: empty"),
]


@needs_data
@pytest.mark.parametrize("label,breaker,message", BROKEN, ids=[b[0] for b in BROKEN])
def test_broken_rows_are_caught(label, breaker, message, tmp_path, dataset, sample_rows) -> None:
    rows = [breaker(r) if r["case_id"] == "case_01" else r for r in sample_rows]
    errors = validate(write_rows(tmp_path / "o.csv", rows), SAMPLE_REQUESTS, dataset)
    assert list(errors) == ["case_01"], errors
    assert any(message in e for e in errors["case_01"]), errors["case_01"]


@needs_data
def test_missing_duplicate_and_header_errors(tmp_path, dataset, sample_rows) -> None:
    rows = [r for r in sample_rows if r["case_id"] != "case_02"] + [sample_rows[0]]
    errors = validate(write_rows(tmp_path / "o.csv", rows), SAMPLE_REQUESTS, dataset)
    assert errors["case_02"] == ["no row for this case_id"]
    assert errors["case_01"] == ["2 rows for this case_id"]
    swapped = (COLUMNS[0], COLUMNS[2], COLUMNS[1], *COLUMNS[3:])
    errors = validate(write_rows(tmp_path / "h.csv", sample_rows, header=swapped), SAMPLE_REQUESTS, dataset)
    assert list(errors) == ["<file>"] and "header" in errors["<file>"][0]
