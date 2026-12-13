"""Token report for an agent run: where the input tokens go.

Usage: python code/scripts/token_report.py <run_dir> [--cases N]

Reads <run_dir>/traces/*.json (and <run_dir>/usage.jsonl for per-turn tokens when a trace predates
per-turn fields). Prints average tokens and cost per case, the cache hit ratio, and the tools ranked
by payload size. A tool result is sent once and then replayed in the history of every later turn, so
"replayed_tokens_est" (size x turns that carry it) is what it really costs in input tokens.

Traces written before payload sizes were recorded are measured by re-running their tool calls
offline against the dataset (the tools are deterministic and read-only; no LLM call is made).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.llm import estimate_cost, load_prices  # noqa: E402
from agent.tools import payload_size  # noqa: E402

TOKENS = ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens", "thinking_tokens")


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file (missing file: none)."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def turn_tokens(trace: dict, usage_rows: dict[str, dict]) -> list[dict]:
    """Per-turn token counts from the trace, else from usage.jsonl by purpose (case:turnN)."""
    turns = []
    for i, turn in enumerate(trace["turns"], start=1):
        if "input_tokens" in turn:
            turns.append({k: turn.get(k, 0) for k in TOKENS})
        else:
            row = usage_rows.get(f"{trace['case_id']}:turn{i}", {})
            turns.append({k: row.get(k, 0) for k in TOKENS})
    return turns


def measured_calls(trace: dict) -> list[dict]:
    """Tool calls with payload sizes, replaying calls offline when the trace has no sizes."""
    calls = trace["tool_calls"]
    if all("result_chars" in c for c in calls):
        return calls
    from agent.agent import default_dataset
    from agent.tools import CaseSession
    session = CaseSession(default_dataset(), trace["case_id"])
    gates = iter(g for g in trace["gate_results"] if g.get("submission") != "fallback")
    out = []
    for call in calls:
        if "result_chars" in call:
            out.append(call)
        elif call["tool"] == "submit_plan":
            gate = {k: v for k, v in next(gates, {}).items() if k != "submission"}
            out.append({**call, **payload_size(gate)})
        else:
            session.call(call["tool"], call["arguments"])
            out.append({**call, **{k: session.calls[-1][k] for k in ("result_chars", "result_tokens_est")}})
    return out


def call_turns(trace: dict, n_calls: int) -> list[int]:
    """The 1-based turn that issued each tool call, from the per-turn function_calls lists."""
    issued = [i for i, turn in enumerate(trace["turns"], start=1) for _ in turn["function_calls"]]
    return (issued + [len(trace["turns"])] * n_calls)[:n_calls]


def report(run_dir: Path, limit: int | None = None) -> str:
    """The report as text."""
    traces = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "traces").glob("*.json"))]
    traces = traces[:limit] if limit else traces
    if not traces:
        return f"no traces in {run_dir / 'traces'}"
    usage_rows = {r["purpose"]: r for r in read_jsonl(run_dir / "usage.jsonl") if r.get("purpose")}
    prices = load_prices()
    totals = defaultdict(float)
    tools: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    lines = ["## Per case", "",
             "| case | turns | tool calls | input | cache read | cache write | largest prompt | output | thinking | cost USD |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for trace in traces:
        turns = turn_tokens(trace, usage_rows)
        tok = {k: sum(t[k] for t in turns) for k in TOKENS}
        model = trace.get("model", "")
        cost = sum(estimate_cost(prices, model, t["input_tokens"], t["output_tokens"] + t["thinking_tokens"],
                                 t["cached_tokens"], t["cache_write_tokens"]) for t in turns)
        largest = max([trace.get("max_prompt_tokens", 0)] + [t["input_tokens"] for t in turns])
        totals["max_prompt"] = max(totals["max_prompt"], largest)
        calls = measured_calls(trace)
        for call, turn in zip(calls, call_turns(trace, len(calls))):
            bucket = tools[call["tool"]]
            bucket["calls"] += 1
            bucket["chars"] += call["result_chars"]
            bucket["tokens"] += call["result_tokens_est"]
            bucket["replayed"] += call["result_tokens_est"] * max(len(turns) - turn, 0)
        for k in TOKENS:
            totals[k] += tok[k]
        totals["turns"] += len(turns)
        totals["calls"] += len(calls)
        totals["cost"] += cost
        totals["first_turn_input"] += turns[0]["input_tokens"] if turns else 0
        lines.append(f"| {trace['case_id']} | {len(turns)} | {len(calls)} | {tok['input_tokens']:,} | "
                     f"{tok['cached_tokens']:,} | {tok['cache_write_tokens']:,} | {largest:,} | "
                     f"{tok['output_tokens']:,} | {tok['thinking_tokens']:,} | {cost:.4f} |")

    n = len(traces)
    ratio = totals["cached_tokens"] / totals["input_tokens"] if totals["input_tokens"] else 0.0
    head = [f"# Token report: {run_dir}", "",
            f"- cases: {n}; prices: {prices.get('models', {}).get(traces[0].get('model'), {}).get('source', 'default')}",
            f"- average per case: {totals['input_tokens'] / n:,.0f} input ({totals['cached_tokens'] / n:,.0f} cached), "
            f"{totals['output_tokens'] / n:,.0f} output, {totals['thinking_tokens'] / n:,.0f} thinking; "
            f"{totals['turns'] / n:.1f} turns, {totals['calls'] / n:.1f} tool calls",
            f"- first-turn input (system instruction + tool declarations + opening message): "
            f"{totals['first_turn_input'] / n:,.0f} tokens per case, paid again on every turn",
            f"- cache hit ratio (cache read / input tokens): {ratio:.1%}; cache writes "
            f"{totals['cache_write_tokens'] / n:,.0f} tokens per case",
            f"- largest single prompt: {totals['max_prompt']:,.0f} tokens",
            f"- average cost per case: ${totals['cost'] / n:.4f}; projected for 500 cases: ${totals['cost'] / n * 500:.2f}",
            ""]
    ranked = sorted(tools.items(), key=lambda kv: -kv[1]["replayed"])
    tool_lines = ["## Tools by payload size", "",
                  "replayed_tokens_est = result tokens x later turns that resend it in the history.", "",
                  "| tool | calls | avg chars | avg tokens est | total tokens est | replayed tokens est |",
                  "|---|---:|---:|---:|---:|---:|"]
    for name, b in ranked:
        tool_lines.append(f"| {name} | {b['calls']:.0f} | {b['chars'] / b['calls']:,.0f} | "
                          f"{b['tokens'] / b['calls']:,.0f} | {b['tokens']:,.0f} | {b['replayed']:,.0f} |")
    return "\n".join(head + tool_lines + [""] + lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--cases", type=int, default=None, help="only the first N traces")
    args = parser.parse_args()
    print(report(args.run_dir, args.cases), end="")


if __name__ == "__main__":
    main()
