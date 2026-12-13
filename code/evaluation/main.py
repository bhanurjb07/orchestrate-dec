"""Evaluator: one verdict per scored case, plus the token usage report, from a finished run.

    python evaluation/main.py --run-dir runs/<id> [--output ../output.csv] [--sample-run-dir runs/<sample id>]

For every scored case it reads the output row and the trace (runs/<id>/traces/<case_id>.json) and
checks three things, independently of the agent:
- Evidence: the tools called, every cited source_id was returned by a tool (the trace's tool calls
  are replayed read-only on a fresh session), and no citation is dated after as_of.
- Reasoning: decision_metrics equal metrics.py values; analyzed comparisons use real comparison and
  arm IDs; proposed tests have arms, varied, held_fixed and a decision_rule; test cost fields are
  present when the question gives test prices.
- Decision: the output validator and the gate's hard checks (budget, eligibility, caps, ad limits,
  secondary limit) pass, and the agreement with the reference allocation.
Verdicts: FAIL for a hard failure, WARN for a fallback plan or a soft issue, PASS otherwise.
Writes evaluation/evaluation.md and evaluation/usage_report.md. No model calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from agent.agent import default_dataset, pairs_for  # noqa: E402
from agent.constraints import Constraints  # noqa: E402
from agent.gate import check_plan  # noqa: E402
from agent.llm import _read_jsonl, load_prices, usage_summary  # noqa: E402
from agent.plan import COLUMNS, Plan, decision_metrics_from  # noqa: E402
from agent.tools import CaseSession  # noqa: E402
from agent.validate import Context, check_row  # noqa: E402

HERE = Path(__file__).resolve().parent
TEST_FIELDS = ("arms", "varied", "held_fixed", "decision_rule")
COST_FIELDS = ("estimated_cost_usd", "available_for_test_usd", "fits_budget")


def read_rows(path: Path) -> dict[str, dict]:
    """Output rows by case_id."""
    with open(path, encoding="utf-8", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def read_trace(run_dir: Path, case_id: str) -> dict | None:
    path = run_dir / "traces" / f"{case_id}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def returned_ids(dataset, case_id: str, trace: dict) -> set[str]:
    """IDs the agent's tools returned: replay its read-only tool calls on a fresh session."""
    session = CaseSession(dataset, case_id)
    session.media_model = None
    for call in trace.get("tool_calls", []):
        if call.get("tool") != "submit_plan":
            session.call(call["tool"], call.get("arguments") or {})
    return session.seen


def plan_from_row(row: dict) -> Plan:
    cells = {c: json.loads(row[c]) for c in COLUMNS if c.endswith("_json")}
    return Plan(case_id=row["case_id"], allocations=cells["allocations_json"],
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics=cells["decision_metrics_json"],
                creative_recommendations=cells["creative_recommendations_json"],
                comparisons=cells["comparisons_json"], evidence_refs=cells["evidence_refs_json"],
                rationale=row["rationale"])


def evaluate_case(case_id: str, row: dict | None, trace: dict | None, dataset, ctx: Context) -> dict:
    """{"verdict", "reason", "checks"} for one scored case."""
    fails, warns, checks = [], [], {}
    if row is None:
        return {"verdict": "FAIL", "reason": "no output row", "checks": {}}
    request = dataset.requests[case_id]
    problems = check_row(row, request, ctx)
    checks["validator"] = "ok" if not problems else f"{len(problems)} error(s)"
    fails += [f"validator: {p}" for p in problems[:2]]
    if problems:
        return {"verdict": "FAIL", "reason": fails[0], "checks": checks}
    plan = plan_from_row(row)
    if trace is None:
        fails.append("no trace for this case")
        trace = {}
    fallback, emergency = trace.get("fallback"), trace.get("emergency")
    if fallback:
        warns.append(f"{'emergency' if emergency else 'fallback'} plan ({str(fallback)[:120]})")

    # Evidence
    tools = [c.get("tool") for c in trace.get("tool_calls", []) if c.get("tool") != "submit_plan"]
    checks["tools"] = ",".join(sorted(set(tools))) or "none"
    cited = [r.get("source_id") for r in plan.evidence_refs]
    cited += [c.get("source_id") for c in plan.creative_recommendations if c.get("source_id")]
    unknown = [s for s in cited if s not in ctx.dates]
    late = [s for s in cited if s in ctx.dates and ctx.dates[s] and ctx.dates[s] > request.as_of]
    fails += [f"cited unknown ID {s}" for s in unknown[:2]] + [f"cited {s} dated after as_of" for s in late[:2]]
    if trace and not fallback:
        seen = returned_ids(dataset, case_id, trace) | {case_id}
        unreturned = [s for s in cited if s not in seen and s not in unknown]
        if unreturned:
            warns.append(f"cited {len(unreturned)} ID(s) no tool returned, e.g. {unreturned[0]}")
        checks["citations"] = f"{len(cited)} cited, {len(unreturned)} not returned by a tool"
    else:
        checks["citations"] = f"{len(cited)} cited"

    # Reasoning
    constraints = Constraints()
    try:
        constraints = Constraints.from_json(trace.get("constraints") or {})
    except Exception as err:
        warns.append(f"constraints in trace unreadable ({type(err).__name__})")
    session = CaseSession(dataset, case_id)
    pairs = pairs_for(session, constraints)
    expected = json.loads(Plan(case_id, decision_metrics=decision_metrics_from(pairs)).to_row()[3])
    metrics_ok = expected == plan.decision_metrics
    checks["metrics"] = "match metrics.py" if metrics_ok else "differ from metrics.py"
    if not metrics_ok and not emergency:
        fails.append("decision_metrics differ from metrics.py")
    proposed = [c for c in plan.comparisons if c.get("status") == "proposed"]
    analyzed = [c for c in plan.comparisons if c.get("status") == "analyzed"]
    incomplete = [c for c in proposed if any(not c.get(f) for f in TEST_FIELDS)]
    if incomplete:
        warns.append("proposed test missing arms, varied, held_fixed or decision_rule")
    if constraints.test_prices is not None and proposed and \
            not any(all(c.get(f) is not None for f in COST_FIELDS) for c in proposed):
        warns.append("question gives test prices but no proposed test reports its cost")
    checks["comparisons"] = f"{len(analyzed)} analyzed, {len(proposed)} proposed"

    # Decision
    gate = check_plan(plan, session.evidence, pairs, constraints)
    checks["gate"] = "ok" if gate.accepted else ",".join(sorted({v.code for v in gate.violations}))
    fails += [f"gate: {v.code}" for v in gate.violations[:2]]
    agrees = not gate.diff
    checks["reference"] = "agrees" if agrees else f"differs on {len(gate.diff)} pair(s)"
    if not agrees and not fallback:
        warns.append(f"allocation differs from the reference on {len(gate.diff)} pair(s)")
    checks["decided_by"] = "fallback" if fallback else "llm"

    if fails:
        return {"verdict": "FAIL", "reason": fails[0], "checks": checks}
    if warns:
        return {"verdict": "WARN", "reason": warns[0], "checks": checks}
    spent = sum(a["allocation_usd"] for a in plan.allocations)
    return {"verdict": "PASS", "reason": f"${spent:g} allocated, ${plan.unallocated_budget_usd:g} held; "
                                         f"cited evidence dated by as_of; gate and metrics check out",
            "checks": checks}


def score_samples(sample_run_dir: Path, dataset_root: Path) -> dict:
    """Allocation and unallocated matches of sample predictions against dataset/sample_output.csv."""
    predicted = read_rows(sample_run_dir / "sample_predictions.csv")
    expected = read_rows(dataset_root / "sample_output.csv")

    def allocs(row) -> Counter:
        return Counter((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                       for a in json.loads(row["allocations_json"]))

    cases = [c for c in expected if c in predicted]
    alloc = [c for c in cases if allocs(predicted[c]) == allocs(expected[c])]
    unalloc = [c for c in cases if abs(float(predicted[c]["unallocated_budget_usd"]) -
                                       float(expected[c]["unallocated_budget_usd"])) <= 0.01]
    return {"cases": len(cases), "allocations_match": len(alloc), "unallocated_match": len(unalloc),
            "mismatched": [c for c in cases if c not in alloc]}


def evaluation_md(results: dict[str, dict], samples: dict | None, run_dir: Path) -> str:
    verdicts = Counter(r["verdict"] for r in results.values())
    decided = Counter(r["checks"].get("decided_by", "none") for r in results.values())
    agree = sum(r["checks"].get("reference") == "agrees" for r in results.values())
    n = len(results) or 1
    lines = ["# Evaluation", "",
             f"Run: `{run_dir.name}`. Generated by `python evaluation/main.py`; every check is deterministic "
             "and re-derived from the dataset, not taken from the agent's own claims.", "",
             "| measure | value |", "|---|---|",
             f"| scored cases | {len(results)} |",
             *[f"| {v} | {verdicts.get(v, 0)} |" for v in ("PASS", "WARN", "FAIL")],
             f"| decided by the LLM | {decided.get('llm', 0)} |",
             f"| deterministic fallback | {decided.get('fallback', 0)} |",
             f"| agreement with reference allocation | {agree}/{len(results)} ({100 * agree / n:.1f}%) |", ""]
    if samples:
        lines += ["## Sample requests against dataset/sample_output.csv", "",
                  f"- allocations match: {samples['allocations_match']}/{samples['cases']}",
                  f"- unallocated budget matches: {samples['unallocated_match']}/{samples['cases']}",
                  f"- allocation mismatches: {', '.join(samples['mismatched']) or 'none'}", ""]
    lines += ["## Checks", "",
              "- Evidence: tools called; every cited source_id exists, is dated by as_of, and was returned by "
              "a tool (tool calls replayed read-only).",
              "- Reasoning: decision_metrics equal metrics.py; comparison and arm IDs real (validator); "
              "proposed tests complete; cost reported when the question gives test prices.",
              "- Decision: output validator and gate hard checks (budget, eligibility, scope caps, ad limits, "
              "secondary limit); agreement with the reference allocation. Fallback plans are WARN.", "",
              "## Verdicts", "", "case_id | verdict | reason | checks", "---|---|---|---"]
    for case_id, r in results.items():
        checks = "; ".join(f"{k}={v}" for k, v in r["checks"].items())
        lines.append(f"{case_id} | {r['verdict']} | {r['reason'].replace('|', '/')} | {checks.replace('|', '/')}")
    return "\n".join(lines) + "\n"


def usage_md(run_dir: Path, requests: int) -> str:
    usage = usage_summary(run_dir)
    prices = load_prices()["models"]
    rows = list(_read_jsonl(run_dir / "usage.jsonl"))
    providers = sorted({r.get("provider", "?") for r in rows}) or ["none"]
    purposes = Counter("media" if str(r.get("purpose", "")).startswith("media:") else "agent" for r in rows)
    req = requests or 1

    def line(name: str, u: dict) -> str:
        total = u["input_tokens"] + u["output_tokens"] + u["thinking_tokens"]
        return (f"| {name} | {u['calls']} | {u['cache_hits']} | {u['input_tokens']:,} | {u['cached_tokens']:,} | "
                f"{u['cache_write_tokens']:,} | {u['output_tokens']:,} | {u['thinking_tokens']:,} | {total:,} | "
                f"${u['cost_usd']:.4f} |")

    t = usage["total"]
    total_tokens = t["input_tokens"] + t["output_tokens"] + t["thinking_tokens"]
    lines = ["# Token usage and cost", "",
             f"Run: `{run_dir.name}`, the run that produced the submitted output.csv. Source: the per-call "
             f"receipts in `usage.jsonl` (cache hits are replayed replies and are not billed).", "",
             f"- providers: {', '.join(providers)}",
             f"- models: {', '.join(usage['models']) or 'none'}",
             f"- requests (scored cases) in the run: {requests}",
             f"- model calls: {t['calls']} ({purposes.get('agent', 0)} agent turns, {purposes.get('media', 0)} "
             f"media descriptions); cache hits: {t['cache_hits']}",
             f"- input tokens: {t['input_tokens']:,} (of which cache read {t['cached_tokens']:,}, cache write "
             f"{t['cache_write_tokens']:,})",
             f"- output tokens: {t['output_tokens']:,} (+ thinking {t['thinking_tokens']:,})",
             f"- total tokens: {total_tokens:,}; average per request: {total_tokens / req:,.0f}",
             f"- estimated total cost: ${t['cost_usd']:.4f}; per request: ${t['cost_usd'] / req:.5f}", "",
             "## Per model", "",
             "| model | calls | cache hits | input | cache read | cache write | output | thinking | total | cost |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
             *[line(m, u) for m, u in usage["models"].items()], line("**total**", t), "",
             "## Prices", "",
             "USD per 1M tokens from `config/prices.json`; input tokens include cache reads and writes, each "
             "billed at its own rate, and tiered prices are chosen per request by prompt size.", ""]
    for model in usage["models"]:
        p = prices.get(model, {})
        lines.append(f"- {model}: input {p.get('input_per_1m_usd')}, output {p.get('output_per_1m_usd')}, "
                     f"cache read {p.get('cached_input_per_1m_usd')}, cache write {p.get('cache_write_per_1m_usd')}; "
                     f"source: {p.get('source', 'not listed')} (checked {p.get('checked_on')})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="run directory with traces/ and usage.jsonl")
    parser.add_argument("--output", default=str(CODE.parent / "output.csv"))
    parser.add_argument("--sample-run-dir", help="a --sample run dir to score against sample_output.csv")
    parser.add_argument("--out-dir", default=str(HERE), help="where to write the two reports")
    args = parser.parse_args(argv)
    resolve = lambda p: Path(p) if Path(p).is_absolute() else CODE / p  # noqa: E731
    run_dir, out_dir = resolve(args.run_dir), Path(args.out_dir)
    dataset = default_dataset()
    ctx = Context(dataset)
    rows = read_rows(resolve(args.output))
    scored = [c for c, r in dataset.requests.items() if r.source == "scored"]
    results = {c: evaluate_case(c, rows.get(c), read_trace(run_dir, c), dataset, ctx) for c in scored}
    samples = score_samples(resolve(args.sample_run_dir), dataset.root) if args.sample_run_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.md").write_text(evaluation_md(results, samples, run_dir), encoding="utf-8", newline="\n")
    (out_dir / "usage_report.md").write_text(usage_md(run_dir, len(scored)), encoding="utf-8", newline="\n")
    verdicts = Counter(r["verdict"] for r in results.values())
    print(f"{len(results)} scored cases: {dict(verdicts)}; wrote {out_dir / 'evaluation.md'} and usage_report.md")
    if samples:
        print(f"samples: allocations {samples['allocations_match']}/{samples['cases']}, "
              f"unallocated {samples['unallocated_match']}/{samples['cases']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
