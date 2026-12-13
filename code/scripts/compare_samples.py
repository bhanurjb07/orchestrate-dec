"""Compare predicted allocations with dataset/sample_output.csv.

    python code/scripts/compare_samples.py code/runs/dev/sample_predictions.csv
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import DEFAULT_DATASET  # noqa: E402

REFERENCE = DEFAULT_DATASET / "sample_output.csv"
TOLERANCE = 0.01


def read(path: Path) -> dict[str, dict]:
    """Rows by case_id."""
    with open(path, encoding="utf-8", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def amounts(row: dict) -> dict[tuple[str, str], float]:
    """Total allocation per (ad, scope)."""
    totals: dict[tuple[str, str], float] = {}
    for a in json.loads(row["allocations_json"]):
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        totals[key] = totals.get(key, 0.0) + float(a["allocation_usd"])
    return totals


def differences(predicted: dict, expected: dict) -> list[str]:
    """Human-readable allocation and unallocated differences for one case."""
    got, want = amounts(predicted), amounts(expected)
    out = [f"{ad} {scope}: predicted {got.get((ad, scope), 0):g} expected {want.get((ad, scope), 0):g}"
           for ad, scope in sorted(got.keys() | want.keys())
           if abs(got.get((ad, scope), 0) - want.get((ad, scope), 0)) > TOLERANCE]
    p, e = float(predicted["unallocated_budget_usd"]), float(expected["unallocated_budget_usd"])
    if abs(p - e) > TOLERANCE:
        out.append(f"unallocated: predicted {p:g} expected {e:g}")
    return out


def main() -> int:
    """Print per-case matches and differences; exit 1 when any case differs."""
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    predicted, expected = read(Path(sys.argv[1])), read(REFERENCE)
    matched = 0
    for case_id, row in predicted.items():
        if case_id not in expected:
            print(f"{case_id}: not a sample case")
            continue
        diffs = differences(row, expected[case_id])
        if diffs:
            print(f"{case_id}: DIFF")
            for line in diffs:
                print(f"  {line}")
        else:
            matched += 1
            print(f"{case_id}: match")
    compared = sum(1 for c in predicted if c in expected)
    print(f"TOTAL matched={matched}/{compared} (sample cases not predicted: {len(expected.keys() - predicted.keys())})")
    return 0 if matched == compared else 1


if __name__ == "__main__":
    sys.exit(main())
