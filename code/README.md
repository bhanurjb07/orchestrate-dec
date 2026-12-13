# Campaign allocation agent

For each marketing request, the agent splits the budget across ad variants and scopes. It reports
the decision metrics, the comparisons and the creative recommendations, and cites only evidence
dated by the request's `as_of` cutoff. An LLM investigates and writes the plan; deterministic Python
computes every number and checks every plan.

## Setup

From the repository root (Python 3.12):

```
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r code/requirements.txt   # pytest, anthropic, google-genai, imageio-ffmpeg (bundles ffmpeg)
copy code\.env.example code\.env       # macOS/Linux: cp code/.env.example code/.env
```

Then fill in the key in `code/.env`:
- **Anthropic (default):** `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`, or sign in once with
  `ant auth login`. Models default to `claude-haiku-5-5`.
- **Gemini:** `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`.

The dataset is read from `../dataset/` (the kickoff inputs, unchanged).

## Reproduce output.csv

From `code/`:

```
python main.py --run-dir runs/final --time-budget-minutes 120
```

This runs the 500 scored requests and writes `../output.csv`. It writes a trace per case to
`runs/final/traces/<case_id>.json` and per-call usage receipts to `runs/final/usage.jsonl`.
- Every row is checked against the output contract before the file is written. A row that fails is
  replaced by an emergency plan: no allocation, the reason recorded.
- **Time budget:** once it has passed, no new model turn starts. Each case the LLM has not finished
  gets the deterministic reference plan, with the trace's `fallback` set to `time_budget`. The run
  prints how many cases the LLM decided and how many fell back.
- **Other options:**
  - `--sample` runs the 37 sample requests into `runs/<id>/sample_predictions.csv`.
  - `--cases a,b` runs a subset, written to the run dir rather than `../output.csv`.
  - `--workers N` sets how many cases run in parallel.
  - `--offline` replays the LLM response cache only and makes no network calls.

## Evaluate a run

```
python evaluation/main.py --run-dir runs/final [--output ../output.csv] [--sample-run-dir runs/sample]
```

This writes `evaluation/evaluation.md` (one verdict per scored case) and
`evaluation/usage_report.md` (model calls, tokens and cost of the run).

## Optional: describe creatives first

```
python main.py --prepare-media [--sample] [--cases ...]
```

This describes every image and video of the selected cases and their peers once per file and model.
- Results are cached in `cache/media/<ad_id>.json`.
- Calls go through the same rate limit, budget and receipts as the agent (`media:<ad_id>`).
- Without this step, `inspect_creative` returns `status: not_described` with the ad copy and CTA,
  and the agent is told not to describe visuals it has not seen.

## Architecture

```
dataset -> data.py (cutoff split) -> metrics.py -> allocate.py (reference plan) -> gate.py
                                        ^                                            ^
           LLM agent -- read-only tools +-- constraints from the question -- submit_plan +
                                                                        |
                                    rejected 3x / no plan / time -> flagged deterministic fallback
```

1. **Data** (`agent/data.py`): loads the SQLite tables read-only and splits every report into
   visible (reported by `as_of`) and after-cutoff. Only the count of after-cutoff records is ever
   shown.
2. **Metrics** (`agent/metrics.py`): computes the primary metric (cost per outcome or net value) and
   the secondary rate per (ad, eligible scope). Each comes with a status (confirmed, pending,
   unavailable, partial window), `meets_limit` and the source report IDs.
3. **Allocator** (`agent/allocate.py`): the reference allocation. It funds only confirmed pairs that
   meet the limit, in eligible scopes, within scope caps and ad limits, in decision order, and
   records a reason for every candidate.
4. **Agent** (`agent/agent.py`, prompt `prompts/agent_system.md`, version agent-v3): Claude or Gemini
   calls read-only tools (`agent/tools.py`):
   - the case overview, delivery reports, comparisons, video segments, ads and peers;
   - `inspect_creative`, for an image or video description and segment windows;
   - two calculators, `simulate_allocation` and `estimate_test_cost`.

   The agent turns the question's own rules (closed markets, per-ad values, fill order, extra caps,
   test prices, result dates) into a quoted constraints object, then calls `submit_plan`. Code fills
   in the decision metrics and the unallocated amount; the model does no arithmetic.
5. **Gate** (`agent/gate.py`): rejects a plan that breaks the budget, eligibility, scope caps, ad
   limits or the secondary limit, or that cites an ID no tool returned. The violations go back to the
   model, which gets at most 3 submissions.
6. **Fallback**: if the agent cannot finish, the case gets the reference plan, with the reason in
   the trace and in the rationale. Reasons: rejected 3 times, the tool-call cap, no `submit_plan`,
   the budget, the circuit breaker, a cache miss, the prompt size or the time budget.

## How comparisons are used

`get_comparisons` returns each completed A/B test with its arms and deliveries, the verbatim
`changed_element` and `held_fixed`, and pooled primary and secondary metrics per arm.
- **Analyzed comparisons:** the agent cites them by their real comparison and arm IDs. It credits a
  creative element only when `held_fixed` shows the test isolated it. The validator and the evaluator
  check the IDs.
- **Proposed tests:** these list the arms, what varies, what stays fixed, and a decision rule that
  covers both the primary metric and the secondary limit.
- **Test cost:** when the question or an ad limit gives test prices, `estimate_test_cost` reports the
  cost against the budget left after the rollout, and checks the deadline when one is given.

## How the evaluator reviews decisions

`evaluation/main.py` re-derives every check from the dataset instead of trusting the agent:
- **Evidence:** which tools were called. It replays the trace's tool calls on a fresh read-only
  session to confirm every cited ID was returned by a tool. No citation may be dated after `as_of`.
- **Reasoning:** `decision_metrics` must equal `metrics.py`. Comparison and arm IDs must be real.
  Proposed tests must be complete, with costs when prices are given.
- **Decision:** the output validator and the gate's hard checks must pass. The plan is also compared
  with the reference allocation.

Verdicts: **FAIL** for any hard failure; **WARN** for fallback plans, departures from the reference
and soft issues; **PASS** otherwise.

## Nondeterminism, caching and cost

- **Nondeterminism:** LLM replies are not deterministic (Anthropic's current API takes no
  temperature). Every number, every hard check and every fallback plan is deterministic.
- **Caching:** each model reply is cached in `cache/llm_calls.jsonl`, keyed by the full request.
  `--offline` replays a run exactly as cached.
- **Prompt caching:** the system prompt and tool list are byte-identical across cases, and the
  Anthropic provider marks cache breakpoints, so later turns read the earlier prefix from the cache.
- **Cost:** computed from `config/prices.json` (tiered by prompt size, cache reads and writes at
  their own rates) and reported in `evaluation/usage_report.md`. `LLM_BUDGET_USD` caps spend; past
  it, cases fall back.

## Limitations

- **Media descriptions:** they were not pre-computed for the submitted run (`--prepare-media` was
  not run). In that run, creative recommendations rest on the ad copy, the CTA, the video segment
  rows and the comparisons, not on what the images or videos show.
- **Time budget:** cases the LLM did not finish within it use the flagged deterministic fallback.
  Their allocation is the reference allocation, but they have no LLM-written comparisons or
  creative recommendations. They are marked WARN in `evaluation/evaluation.md`.
- **Agent judgement:** the agent reads question rules from free text. A misread rule is caught only
  when it breaks a hard check; otherwise it shows up as a departure from the reference allocation,
  which the evaluator flags.
- **Prices:** model prices are as recorded in `config/prices.json` on the date shown there.

## Layout

| path | purpose |
| --- | --- |
| `main.py` | entry point: runs cases, writes `../output.csv`, `--prepare-media` |
| `agent/` | data, metrics, allocator, gate, tools, agent loop, providers, media, validator, writer |
| `prompts/` | the agent system prompt and the media-description prompt (each versioned) |
| `config/prices.json` | model prices used for cost estimates |
| `evaluation/` | evaluator and its two reports |
| `scripts/` | `llm_smoke.py`, `token_report.py`, `survey_media.py`, `compare_samples.py`, `package.py` |
| `tests/` | pytest suite (fake providers only, no network) |
| `traces/` | scored agent traces of the submitted run (present in `code.zip`) |

Package the submission: `python scripts/package.py --run-dir runs/final` builds `../code.zip` and
refuses to build if a staged file contains an API key.
