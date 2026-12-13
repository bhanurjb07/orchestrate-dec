# Campaign allocation agent: solution README

Status: setup only. The agent and evaluator are not implemented yet.
Data findings, confirmed formulas and open questions are in [`../docs/data_notes.md`](../docs/data_notes.md).

## Planned architecture

```
marketing_requests.csv ─► agent loop (LLM) ─► read-only tools ─► evidence bundle
                                   │
                                   ▼
                     deterministic metrics (Python)
                                   │
                                   ▼
                     gate: budget, eligibility, caps, secondary limit
                                   │
                                   ▼
                        output.csv row + agent trace
```

1. **LLM agent investigates.** For each request it reads the brief and the question, then calls
   read-only tools: scopes for the case, deliveries, ads and creatives, outcome and secondary reports,
   A/B tests, video segments, ad limits and peer ads. Every tool applies the `as_of` cutoff itself,
   so the model never sees evidence from after the cutoff. The LLM's work is judgement: reading the
   question's extra rules, interpreting creatives, and drafting the creative recommendations,
   comparisons and rationale.
2. **Deterministic Python computes the numbers.** Cost per outcome, net value, outcome counts,
   secondary rates, statuses (confirmed/pending/…), `meets_limit`, test cost and feasibility. The LLM
   does no arithmetic. It quotes the computed values.
3. **A gate checks the decision.** Before a row is written, Python verifies that every allocation is
   in an eligible scope, within the scope cap and the effective ad limit, funds only ads whose
   secondary metric is confirmed and within the limit, and that allocations plus unallocated equal the
   budget. A failed check is sent back to the agent or the allocation is clamped, and the trace
   records it.
4. **Evaluator.** `evaluation/main.py` replays the traces and grades evidence, reasoning and decision
   for each case. It writes `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Layout

| path | purpose |
| --- | --- |
| `agent/` | agent loop, tools, metrics and gate (to be written) |
| `evaluation/` | evaluator and its reports |
| `scripts/explore.py` | read-only dataset explorer (standard library only) |
| `tests/` | pytest tests for metrics and gate, checked against `sample_output.csv` |
| `main.py` | entry point that will write `../output.csv` |

## Setup

```
python -m venv .venv
.venv\Scripts\activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r code/requirements.txt
python code/scripts/explore.py --joins
```

## LLM runtime (Gemini)

Settings come from environment variables or `code/.env` (copy `code/.env.example`; never commit a key).
`agent/llm.py` is the transport: response cache (`code/cache/llm_calls.jsonl`, `LLM_OFFLINE=1` replays
it with no network), per-model rate limit, retries on 429/500/503/timeouts, a USD budget with a
circuit breaker, and usage receipts in `code/runs/<run_id>/usage.jsonl`. Prices come only from
`code/config/prices.json` (gemini-3.7-flash verified 2026-12-13; cached input tokens are billed at the
cached rate; gemini-3.5-flash-lite is still a placeholder). `AGENT_THINKING_LEVEL` (default `low`) sets
the agent model's thinking level. Manual live check: `python code/scripts/llm_smoke.py`.
Token use of a run: `python code/scripts/token_report.py code/runs/<run_id>` (notes in `docs/token_notes.md`).

## Running the agent

From `code/`:

```
python main.py --sample --run-dir runs/dev              # 37 sample cases -> runs/dev/sample_predictions.csv
python scripts/compare_samples.py runs/dev/sample_predictions.csv
python main.py                                          # scored cases -> ../output.csv
```

`--cases a,b` runs a subset, `--workers N` sets parallel cases, `--offline` replays the LLM cache only.
The system prompt is `prompts/agent_system.md` (versioned by its first line). Each case writes a trace
to `runs/<run_id>/traces/<case_id>.json`. When the agent cannot finish (3 rejected submissions, 20 tool
calls, no submit_plan, budget, circuit breaker or cache miss) the case gets the deterministic reference
plan and the trace records why.
