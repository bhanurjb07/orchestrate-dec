"""Run the agent over requests and write predictions.

    python main.py --sample [--cases case_01,case_03] [--run-dir runs/dev] [--workers N] [--offline]
    python main.py                      # scored run: every scored request -> ../output.csv
    python main.py --prepare-media [--sample] [--cases ...]   # describe the creatives first, then exit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent.agent import default_dataset, emergency_plan, fallback_plan, run_case  # noqa: E402
from agent.config import CODE_DIR, Config  # noqa: E402
from agent.constraints import Constraints  # noqa: E402
from agent.llm import usage_summary  # noqa: E402
from agent.media import describe_creative  # noqa: E402
from agent.plan import COLUMNS, Plan  # noqa: E402
from agent.providers import make_client  # noqa: E402
from agent.tools import CaseSession  # noqa: E402
from agent.validate import Context, check_row  # noqa: E402
from agent.writer import write_output  # noqa: E402

OUTPUT = CODE_DIR.parent / "output.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="run the sample requests instead of the scored ones")
    parser.add_argument("--cases", help="comma-separated case IDs to run (subset)")
    parser.add_argument("--run-dir", help="run directory (default runs/<UTC timestamp>, relative to code/)")
    parser.add_argument("--workers", type=int, help="parallel cases (default LLM_WORKERS)")
    parser.add_argument("--offline", action="store_true", help="replay the LLM cache only; no network")
    parser.add_argument("--time-budget-minutes", type=float,
                        help="after this many minutes no new model turn starts; unfinished cases get the "
                             "deterministic fallback plan (reason time_budget)")
    parser.add_argument("--prepare-media", action="store_true",
                        help="describe every creative of the selected cases and their peers, then exit")
    return parser.parse_args(argv)


def select_cases(dataset, sample: bool, cases: str | None) -> list[str]:
    """Case IDs to run, in request-file order."""
    source = "sample" if sample else "scored"
    order = [c for c, r in dataset.requests.items() if r.source == source]
    if not cases:
        return order
    wanted = [c.strip() for c in cases.split(",") if c.strip()]
    unknown = [c for c in wanted if c not in order]
    if unknown:
        raise SystemExit(f"not {source} cases: {unknown}")
    return [c for c in order if c in wanted]


def recover(dataset, case_id: str, err: BaseException) -> tuple[Plan, dict]:
    """A plan for a case whose run crashed: the deterministic fallback, or an empty-allocation
    emergency plan when the fallback itself crashes. Never raises."""
    reason = f"crash: {type(err).__name__}: {err}"
    trace = {"case_id": case_id, "fallback": reason, "gate_results": [], "agreement_with_reference": None,
             "usage": {}}
    try:
        plan, _, _ = fallback_plan(CaseSession(dataset, case_id), Constraints(), reason)
    except Exception as fallback_err:
        reason = f"{reason}; fallback crashed: {type(fallback_err).__name__}: {fallback_err}"
        plan = emergency_plan(dataset, case_id, reason)
        trace.update(fallback=reason, emergency=True)
    return plan, trace


def run_all(case_ids: list[str], client, config: Config, run_dir: Path, workers: int,
            dataset=None, deadline: float | None = None) -> dict[str, tuple]:
    """Run cases in parallel; an unexpected crash becomes a fallback (or emergency) plan for that case.
    Past the deadline (time.monotonic()), cases still waiting or mid-run fall back with time_budget."""
    dataset = dataset or default_dataset()
    results: dict[str, tuple] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(run_case, c, client, config, run_dir, dataset, deadline): c for c in case_ids}
        for future in as_completed(futures):
            case_id = futures[future]
            try:
                results[case_id] = future.result()
            except Exception as err:
                results[case_id] = recover(dataset, case_id, err)
            plan, trace = results[case_id]
            print(f"{case_id}: {'fallback: ' + trace['fallback'] if trace.get('fallback') else 'accepted'}",
                  flush=True)
    return results


def creative_ads(dataset, case_ids: list[str]) -> list:
    """Ads of the cases and of their peers, each once, in case order."""
    ads: dict = {}
    for case_id in case_ids:
        evidence = dataset.case_evidence(case_id)
        for ad in evidence.ads + evidence.peers.ads:
            ads.setdefault(ad.ad_id, ad)
    return list(ads.values())


def prepare_media(case_ids: list[str], client, config: Config, run_dir: Path, workers: int,
                  dataset=None, cache_dir: Path | None = None, describe=describe_creative) -> dict:
    """Describe every creative the cases can cite, through the client's rate limit, budget and
    receipts (purpose media:<ad_id>). Ads sharing a file wait for its first description and reuse it.
    A failure is recorded per ad, never raised. Writes media_report.json in the run dir."""
    dataset = dataset or default_dataset()
    groups: dict = {}
    for ad in creative_ads(dataset, case_ids):
        groups.setdefault(ad.media_path or f"none:{ad.ad_id}", []).append(ad)
    report: dict[str, dict] = {}

    def describe_group(ads: list) -> None:
        for ad in ads:
            try:
                facts = describe(ad, client, config, dataset=dataset, cache_dir=cache_dir)
                report[ad.ad_id] = {"status": facts.status, "media_type": facts.media_type,
                                    **({"reason": facts.reason} if facts.reason else {})}
            except Exception as err:  # one bad creative must not stop the batch
                report[ad.ad_id] = {"status": "failed", "error": f"{type(err).__name__}: {err}"}
            print(f"{ad.ad_id}: {report[ad.ad_id]['status']}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for future in as_completed([pool.submit(describe_group, ads) for ads in groups.values()]):
            future.result()
    counts = Counter(r["status"] for r in report.values())
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "media_report.json").write_text(json.dumps({"cases": case_ids, "counts": dict(counts), "ads": report},
                                                          indent=1, sort_keys=True), encoding="utf-8")
    return {"ads": len(report), "files": len(groups), "counts": dict(counts)}


def repair_invalid(results: dict[str, tuple], errors: dict[str, list[str]], dataset=None) -> None:
    """Replace each plan that fails the output contract with the emergency plan (no allocation, reason
    recorded), so the run can still write every row."""
    dataset = dataset or default_dataset()
    for case_id, problems in errors.items():
        reason = "invalid row: " + "; ".join(problems[:3])
        plan, trace = results[case_id]
        trace = {**trace, "fallback": reason, "emergency": True}
        results[case_id] = (emergency_plan(dataset, case_id, reason), trace)


def decided_counts(results: dict[str, tuple]) -> Counter:
    """How each case was decided: llm, or fallback:<reason kind>."""
    return Counter("llm" if not t.get("fallback") else "fallback:" + str(t["fallback"]).split(":")[0]
                   for _, t in results.values())


def row_errors(plans: list[Plan]) -> dict[str, list[str]]:
    """Output-contract errors per case, from agent/validate.py."""
    dataset = default_dataset()
    ctx = Context(dataset)
    errors = {}
    for plan in plans:
        problems = check_row(dict(zip(COLUMNS, plan.to_row())), dataset.requests[plan.case_id], ctx)
        if problems:
            errors[plan.case_id] = problems
    return errors


def summary(results: dict[str, tuple], run_dir: Path) -> str:
    """One block of run statistics."""
    traces = [t for _, t in results.values()]
    fallbacks = Counter(t["fallback"].split(":")[0] for t in traces if t.get("fallback"))
    rejections = sum(1 for t in traces for g in t.get("gate_results", [])
                     if g.get("submission") != "fallback" and not g.get("accepted"))
    agree = sum(1 for t in traces if t.get("agreement_with_reference"))
    usage = usage_summary(run_dir)["total"]
    decided = decided_counts(results)
    llm = decided.pop("llm", 0)
    return "\n".join([
        f"cases: {len(traces)}",
        f"decided by the LLM: {llm}; fallback: {sum(decided.values())} {dict(decided) if decided else ''}".rstrip(),
        f"fallbacks: {sum(fallbacks.values())} {dict(fallbacks) if fallbacks else ''}".rstrip(),
        f"gate rejections: {rejections}",
        f"agreement with reference allocation: {agree}/{len(traces)}",
        f"live LLM calls: {usage['calls']}, cache hits: {usage['cache_hits']}",
        f"tokens: input {usage['input_tokens']} (cache read {usage['cached_tokens']}, "
        f"cache write {usage['cache_write_tokens']}), output {usage['output_tokens']}, "
        f"thinking {usage['thinking_tokens']}",
        f"largest prompt in a case: {max((t.get('max_prompt_tokens', 0) for t in traces), default=0)} tokens",
        f"estimated cost: ${usage['cost_usd']:.4f} (prices from config/prices.json)",
    ])


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    config = Config.from_env()
    if args.offline:
        config = replace(config, offline=True)
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = run_dir if run_dir.is_absolute() else CODE_DIR / run_dir
    case_ids = select_cases(default_dataset(), args.sample, args.cases)
    client = make_client(config, run_id=run_dir.name, runs_dir=run_dir.parent)
    if args.prepare_media:
        print(f"describing creatives of {len(case_ids)} case(s) with {config.provider}/{config.media_model}; "
              f"run dir {run_dir}", flush=True)
        result = prepare_media(case_ids, client, config, run_dir, args.workers or config.workers)
        usage = usage_summary(run_dir)["total"]
        print(f"ads: {result['ads']} ({result['files']} media files); statuses: {result['counts']}")
        print(f"live LLM calls: {usage['calls']}, cache hits: {usage['cache_hits']}, "
              f"estimated cost: ${usage['cost_usd']:.4f}")
        return 0 if not result["counts"].get("failed") else 1
    print(f"running {len(case_ids)} case(s) with {config.provider}/{config.agent_model}; run dir {run_dir}",
          flush=True)

    deadline = time.monotonic() + args.time_budget_minutes * 60 if args.time_budget_minutes is not None else None
    results = run_all(case_ids, client, config, run_dir, args.workers or config.workers, deadline=deadline)
    errors = row_errors([results[c][0] for c in case_ids])
    if errors:
        for case_id, problems in errors.items():
            for problem in problems:
                print(f"INVALID {case_id}: {problem} (replaced by the emergency plan)")
        repair_invalid(results, errors)
        errors = row_errors([results[c][0] for c in case_ids])
        if errors:
            print("nothing written: rows still invalid after the emergency plan")
            return 1
    plans = [results[c][0] for c in case_ids]
    target = run_dir / "sample_predictions.csv" if args.sample else OUTPUT
    partial = args.sample or bool(args.cases)
    if not args.sample and args.cases:
        target = run_dir / "partial_predictions.csv"  # never overwrite output.csv with a subset
    target.parent.mkdir(parents=True, exist_ok=True)
    write_output(plans, target, order=case_ids if partial else None)
    print(f"wrote {target}")
    print(summary(results, run_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
