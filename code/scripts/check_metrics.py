"""Compare agent.metrics.pair_metrics with decision_metrics_json in sample_output.csv.

Usage: python code/scripts/check_metrics.py
Exit code 0 when every sample row matches and no rows are missing or extra.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import Dataset  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402

FIELDS = ("primary.value", "primary.status", "secondary.value", "secondary.status",
          "secondary.meets_limit")
TOLERANCE = 0.005


def get(row: dict, dotted: str):
    """Read a dotted field such as 'primary.value' from a metric row."""
    first, second = dotted.split(".")
    return row[first][second]


def same(a, b) -> bool:
    """Equal, with float tolerance for numbers (bools compared exactly)."""
    numeric = (int, float)
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, numeric) and isinstance(b, numeric)):
        return a == b
    return abs(a - b) <= TOLERANCE


def load_sample_output(dataset: Dataset) -> dict[str, list[dict]]:
    """decision_metrics_json per case from sample_output.csv."""
    with open(dataset.root / "sample_output.csv", encoding="utf-8", newline="") as f:
        return {r["case_id"]: json.loads(r["decision_metrics_json"]) for r in csv.DictReader(f)}


def key(row: dict) -> tuple[str, str]:
    """Match key: (ad_variant_id, scope_id)."""
    return row["ad_variant_id"], row["scope"]["scope_id"]


def compare_case(ours: list[dict], theirs: list[dict]) -> tuple[int, list[str], list, list]:
    """Return matched count, field mismatches, extra keys and missing keys."""
    mine = {key(r): r for r in ours}
    expected = {key(r): r for r in theirs}
    mismatches, matched = [], 0
    for k in sorted(mine.keys() & expected.keys()):
        diffs = [f"{f}: ours={get(mine[k], f)!r} sample={get(expected[k], f)!r}"
                 for f in FIELDS if not same(get(mine[k], f), get(expected[k], f))]
        if diffs:
            mismatches += [f"{k[0]} {k[1]} {d}" for d in diffs]
        else:
            matched += 1
    return matched, mismatches, sorted(mine.keys() - expected.keys()), sorted(expected.keys() - mine.keys())


def main() -> int:
    """Run the comparison over every sample case and print a report."""
    dataset = Dataset()
    samples = load_sample_output(dataset)
    case_ids = [c for c, r in dataset.requests.items() if r.source == "sample"]
    totals = {"rows": 0, "matched": 0, "mismatch": 0, "extra": 0, "missing": 0}
    problems: list[str] = []
    print(f"{'case':<10}{'objective':<24}{'sample':>7}{'ours':>6}{'match':>7}{'diff':>6}{'extra':>7}{'miss':>6}")
    for case_id in case_ids:
        ours = [p.to_json() for p in pair_metrics(dataset.case_evidence(case_id))]
        theirs = samples.get(case_id, [])
        matched, diffs, extra, missing = compare_case(ours, theirs)
        bad_rows = len({d.split(" ")[0] + d.split(" ")[1] for d in diffs})
        print(f"{case_id:<10}{dataset.requests[case_id].objective:<24}{len(theirs):>7}{len(ours):>6}"
              f"{matched:>7}{bad_rows:>6}{len(extra):>7}{len(missing):>6}")
        problems += [f"{case_id} MISMATCH {d}" for d in diffs]
        problems += [f"{case_id} EXTRA (ours only) {k}" for k in extra]
        problems += [f"{case_id} MISSING (sample only) {k}" for k in missing]
        for name, n in (("rows", len(theirs)), ("matched", matched), ("mismatch", bad_rows),
                        ("extra", len(extra)), ("missing", len(missing))):
            totals[name] += n
    print("\nTOTAL", ", ".join(f"{k}={v}" for k, v in totals.items()))
    print("\n".join(problems) if problems else "All sample rows match.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
