"""Compare allocate() (empty Constraints) with the allocations in sample_output.csv.

Usage: python code/scripts/check_allocations.py
A mismatch prints the case question for review; if a rule stated only in the question explains it,
record it as "needs constraint: <quote>" for the LLM extractor instead of special-casing code.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.allocate import allocate  # noqa: E402
from agent.data import Dataset  # noqa: E402
from agent.metrics import pair_metrics  # noqa: E402

TOLERANCE = 0.01


def as_set(allocations: list[dict]) -> dict[tuple[str, str], float]:
    """{(ad, scope): amount}, summing repeated pairs."""
    out: dict[tuple[str, str], float] = {}
    for a in allocations:
        k = (a["ad_variant_id"], a["scope"]["scope_id"])
        out[k] = out.get(k, 0.0) + float(a["allocation_usd"])
    return out


def compare(ours: dict, theirs: dict) -> list[str]:
    """Differences per (ad, scope)."""
    lines = []
    for k in sorted(ours.keys() | theirs.keys()):
        a, b = ours.get(k), theirs.get(k)
        if a is None or b is None or abs(a - b) > TOLERANCE:
            lines.append(f"{k[0]} {k[1]}: ours={a} sample={b}")
    return lines


def main() -> int:
    """Run the comparison and print a per-case table plus every mismatch."""
    dataset = Dataset()
    with open(dataset.root / "sample_output.csv", encoding="utf-8", newline="") as f:
        samples = {r["case_id"]: r for r in csv.DictReader(f)}
    problems, matched, flagged = [], 0, 0
    print(f"{'case':<10}{'objective':<24}{'budget':>8}{'s.alloc':>9}{'ours':>6}{'s.unalloc':>10}"
          f"{'ours':>8}  {'result':<8}review flags")
    for case_id, request in dataset.requests.items():
        if request.source != "sample":
            continue
        evidence = dataset.case_evidence(case_id)
        result = allocate(evidence, pair_metrics(evidence))
        sample = samples[case_id]
        theirs = as_set(json.loads(sample["allocations_json"]))
        diffs = compare(as_set(result.allocations), theirs)
        unalloc = float(sample["unallocated_budget_usd"])
        if abs(unalloc - result.unallocated_budget_usd) > TOLERANCE:
            diffs.append(f"unallocated: ours={result.unallocated_budget_usd} sample={unalloc}")
        flags = sorted({f for t in result.trace for f in t.flags})
        flagged += any(t.needs_review for t in result.trace)
        matched += not diffs
        print(f"{case_id:<10}{request.objective:<24}{request.budget_usd:>8g}{len(theirs):>9}"
              f"{len(result.allocations):>6}{unalloc:>10g}{result.unallocated_budget_usd:>8g}  "
              f"{'match' if not diffs else 'MISMATCH':<8}{','.join(flags)}")
        if diffs:
            problems.append(f"{case_id}: " + "; ".join(diffs) + f"\n    question: {request.question}")
    total = sum(1 for r in dataset.requests.values() if r.source == "sample")
    print(f"\nTOTAL matched={matched}/{total}, cases with needs_review flags={flagged}")
    print("\n".join(problems) if problems else "All sample allocations match with empty Constraints.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
