"""Tests for the final-run pieces: the time budget, row repair, the evaluator, the usage report and
the packager. No network."""

import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import main  # noqa: E402
from agent.agent import TIME_BUDGET, default_dataset, run_case  # noqa: E402
from agent.plan import COLUMNS  # noqa: E402
from agent.validate import Context  # noqa: E402
from test_agent import CASE, CONFIG, GOOD_ALLOCATIONS, INVESTIGATE, ScriptedClient, reference, submission  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"
sys.path.insert(0, str(EVAL_DIR))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("evaluator", EVAL_DIR / "main.py")
evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluator)


# ---------- time budget ----------

def test_expired_deadline_falls_back_without_a_model_call(tmp_path) -> None:
    client = ScriptedClient([])
    plan, trace = run_case(CASE, client, CONFIG, tmp_path, default_dataset(), deadline=time.monotonic() - 1)
    assert trace["fallback"] == TIME_BUDGET and client.requests == []
    assert plan.allocations == reference().allocations
    assert (tmp_path / "traces" / f"{CASE}.json").is_file()


def test_deadline_stops_between_turns(tmp_path) -> None:
    class SlowClient(ScriptedClient):
        def generate(self, *args, **kwargs):
            response = super().generate(*args, **kwargs)
            time.sleep(0.05)
            return response

    client = SlowClient(INVESTIGATE + [[("submit_plan", submission())]])
    _, trace = run_case(CASE, client, CONFIG, tmp_path, default_dataset(), deadline=time.monotonic() + 0.02)
    assert trace["fallback"] == TIME_BUDGET and len(client.requests) == 1


def test_run_all_counts_llm_and_fallback(tmp_path) -> None:
    results = main.run_all([CASE, "case_03"], ScriptedClient([]), CONFIG, tmp_path, workers=2,
                           dataset=default_dataset(), deadline=time.monotonic() - 1)
    assert main.decided_counts(results) == {"fallback:time_budget": 2}
    assert main.row_errors([p for p, _ in results.values()]) == {}
    assert "decided by the LLM: 0; fallback: 2" in main.summary(results, tmp_path)


def test_invalid_rows_are_replaced_by_the_emergency_plan(tmp_path) -> None:
    results = main.run_all([CASE], ScriptedClient([]), CONFIG, tmp_path, workers=1, dataset=default_dataset(),
                           deadline=time.monotonic() - 1)
    plan, trace = results[CASE]
    plan.rationale = ""
    errors = main.row_errors([plan])
    assert errors
    main.repair_invalid(results, errors)
    fixed, trace = results[CASE]
    assert main.row_errors([fixed]) == {} and trace["emergency"] and "invalid row" in trace["fallback"]


# ---------- evaluator ----------

def write_rows(path: Path, plans) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for plan in plans:
            writer.writerow(plan.to_row())
    return path


def evaluate(tmp_path, plan, trace) -> dict:
    write_rows(tmp_path / "out.csv", [plan])
    row = evaluator.read_rows(tmp_path / "out.csv")[plan.case_id]
    dataset = default_dataset()
    return evaluator.evaluate_case(plan.case_id, row, trace, dataset, Context(dataset))


def agent_run(tmp_path, refs=None):
    client = ScriptedClient(INVESTIGATE + [[("submit_plan", submission(refs=refs))]])
    return run_case(CASE, client, CONFIG, tmp_path, default_dataset())


def test_evaluator_passes_a_clean_llm_plan(tmp_path) -> None:
    plan, trace = agent_run(tmp_path)
    assert trace["fallback"] is None
    result = evaluate(tmp_path, plan, json.loads(json.dumps(trace, default=str)))
    assert result["verdict"] == "PASS", result
    assert result["checks"]["decided_by"] == "llm" and result["checks"]["metrics"] == "match metrics.py"
    assert "get_request" in result["checks"]["tools"]


def test_evaluator_warns_on_fallback(tmp_path) -> None:
    plan, trace = run_case(CASE, ScriptedClient([]), CONFIG, tmp_path, default_dataset(), deadline=0)
    result = evaluate(tmp_path, plan, trace)
    assert result["verdict"] == "WARN" and "time_budget" in result["reason"]


def test_evaluator_fails_on_changed_metrics_and_late_citations(tmp_path) -> None:
    plan, trace = agent_run(tmp_path)
    plan.decision_metrics[0]["primary"]["value"] = 0.01
    assert evaluate(tmp_path, plan, trace)["verdict"] == "FAIL"
    plan, trace = agent_run(tmp_path)
    dates = default_dataset().record_dates()
    as_of = default_dataset().requests[CASE].as_of
    late = next(i for i, d in dates.items() if d and d > as_of)
    plan.evidence_refs.append({"source_id": late, "detail": "after the cutoff"})
    result = evaluate(tmp_path, plan, trace)
    assert result["verdict"] == "FAIL"


def test_evaluator_fails_without_a_row_and_warns_on_unreturned_citation(tmp_path) -> None:
    dataset = default_dataset()
    assert evaluator.evaluate_case(CASE, None, None, dataset, Context(dataset))["verdict"] == "FAIL"
    plan, trace = agent_run(tmp_path)
    trace["tool_calls"] = [c for c in trace["tool_calls"] if c["tool"] == "submit_plan"]  # nothing returned
    result = evaluate(tmp_path, plan, trace)
    assert result["verdict"] == "WARN" and "no tool returned" in result["reason"]


def test_reports_and_sample_scoring(tmp_path) -> None:
    run_dir = tmp_path / "run"
    (run_dir / "traces").mkdir(parents=True)
    receipts = [{"provider": "anthropic", "model": "claude-haiku-5-5", "purpose": "case_01:turn1",
                 "input_tokens": 1000, "cached_tokens": 600, "cache_write_tokens": 100, "output_tokens": 50,
                 "thinking_tokens": 0, "cost_usd": 0.0002},
                {"provider": "anthropic", "model": "claude-haiku-5-5", "purpose": "media:ad_13",
                 "input_tokens": 3000, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 150,
                 "thinking_tokens": 0, "cost_usd": 0.0004}]
    (run_dir / "usage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in receipts), encoding="utf-8")
    report = evaluator.usage_md(run_dir, requests=2)
    assert "model calls: 2 (1 agent turns, 1 media descriptions)" in report
    assert "total tokens: 4,200; average per request: 2,100" in report
    assert "$0.0006" in report and "per request: $0.00030" in report
    assert "| claude-haiku-5-5 | 2 |" in report and "Anthropic pricing page" in report
    plan, _ = agent_run(tmp_path / "a")
    write_rows(run_dir / "sample_predictions.csv", [plan])
    scores = evaluator.score_samples(run_dir, default_dataset().root)
    assert scores["cases"] == 1 and scores["allocations_match"] == 1 and scores["unallocated_match"] == 1


def test_evaluator_cli_writes_both_reports(tmp_path) -> None:
    run_dir = tmp_path / "run"
    results = main.run_all(["case_36"], ScriptedClient([]), CONFIG, run_dir, workers=1,
                           dataset=default_dataset(), deadline=0)
    write_rows(tmp_path / "out.csv", [results["case_36"][0]])
    assert evaluator.main(["--run-dir", str(run_dir), "--output", str(tmp_path / "out.csv"),
                           "--out-dir", str(tmp_path / "eval")]) == 0
    text = (tmp_path / "eval" / "evaluation.md").read_text(encoding="utf-8")
    assert "case_36 | WARN | fallback plan (time_budget)" in text
    scored = [c for c, r in default_dataset().requests.items() if r.source == "scored"]
    assert sum(line.startswith("case_") and not line.startswith("case_id") for line in text.splitlines()) == len(scored)
    assert (tmp_path / "eval" / "usage_report.md").is_file()


# ---------- packager ----------

@pytest.fixture
def package(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("package", Path(__file__).resolve().parents[1] / "scripts" / "package.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code = tmp_path / "repo" / "code"
    for rel, text in {"main.py": "print('hi')\n", "README.md": "# r\n", "requirements.txt": "pytest\n",
                      ".env.example": "ANTHROPIC_API_KEY=\n", ".env": "ANTHROPIC_API_KEY=real-secret-value-123\n",
                      "evaluation/evaluation.md": "x\n", "evaluation/usage_report.md": "x\n",
                      ".venv/lib/x.py": "x\n", "cache/llm_calls.jsonl": "{}\n", "runs/final/traces/case_1.json": "{}\n",
                      "agent/__pycache__/a.pyc": "x", "agent/a.py": "x = 1\n"}.items():
        path = code / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(module, "CODE", code)
    monkeypatch.setattr(module, "STAGE", code.parent / "submission-stage")
    monkeypatch.setattr(module, "ZIP", code.parent / "code.zip")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return module, code


def test_package_builds_a_clean_zip(package) -> None:
    module, code = package
    assert module.main(["--run-dir", str(code / "runs" / "final")]) == 0
    names = set(zipfile.ZipFile(code.parent / "code.zip").namelist())
    assert names == {"main.py", "README.md", "requirements.txt", ".env.example", "evaluation/evaluation.md",
                     "evaluation/usage_report.md", "agent/a.py", "traces/case_1.json"}


def test_package_refuses_a_leaked_key(package) -> None:
    module, code = package
    (code / "agent" / "a.py").write_text("KEY = 'real-secret-value-123'\n", encoding="utf-8")
    assert module.main(["--run-dir", str(code / "runs" / "final")]) == 1
    assert not (code.parent / "code.zip").exists()
    (code / "agent" / "a.py").write_text("KEY = 'sk-ant-api03-" + "A" * 30 + "'\n", encoding="utf-8")
    assert module.main(["--run-dir", str(code / "runs" / "final")]) == 1
