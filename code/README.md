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

## LLM runtime (Anthropic by default, Gemini as a second provider)

Settings come from environment variables or `code/.env` (copy `code/.env.example`; never commit a key).
`LLM_PROVIDER` picks `anthropic` (default; `ANTHROPIC_API_KEY` or an `ant auth login` profile, models
default to `claude-haiku-5-5`) or `gemini` (`GEMINI_API_KEY`, `GEMINI_AGENT_MODEL` / `GEMINI_MEDIA_MODEL`).

- `agent/messages.py`: the provider-neutral conversation (user text, opaque assistant turns replayed
  unchanged, tool results with call IDs).
- `agent/llm.py`: the shared transport.
  - Response cache in `code/cache/llm_calls.jsonl`; `LLM_OFFLINE=1` replays it with no network.
  - Per-model rate limit and retries with backoff that honour the provider's retry hint.
  - A USD budget (`LLM_BUDGET_USD`).
  - A circuit breaker: after repeated failures it waits `LLM_CIRCUIT_COOLDOWN_S`, then lets one
    trial call through.
  - Usage receipts in `code/runs/<run_id>/usage.jsonl`.
- `agent/providers/anthropic_provider.py`: the Messages API.
  - Prompt-cache breakpoints on the tools, the system prompt and the latest turn.
  - Thinking is off unless `AGENT_THINKING_BUDGET` > 0 (adaptive on `claude-haiku-5-5`).
  - Structured output through `output_config`.
- `agent/providers/gemini.py`: `AGENT_THINKING_LEVEL` sets Gemini's thinking level.

Prices come only from `code/config/prices.json`. Claude prices are tiered by prompt size, and cache
reads and writes are billed at their own rates. `AGENT_MAX_PROMPT_TOKENS` (default 90000) makes the
agent ask for submit_plan, then fall back, if a case's prompt keeps growing past it.

- Manual live check: `python code/scripts/llm_smoke.py`.
- Token use of a run: `python code/scripts/token_report.py code/runs/<run_id>` (notes in `docs/token_notes.md`).

## Creative inspection (images and videos)

- `agent/frames.py` extracts video frames with the ffmpeg binary bundled in `imageio-ffmpeg`, so
  nothing is installed system-wide. It takes one frame per second up to 20 s, otherwise one every
  2 s, plus every segment-window boundary, at most 24 frames, long side at most 768 px.
- `agent/media.py` has `describe_creative`.
  - It sends the image or the labelled frames to `MEDIA_MODEL` with `prompts/media_describe.md`.
  - The reply must match a schema; one retry is allowed.
  - Results are cached in `code/cache/media/<ad_id>.json`, keyed by file sha256, model and prompt
    version, so ads that share a file share one description.
  - Ad copy and CTA always come from `ads.sqlite`.
- To describe creatives before a run: `python main.py --prepare-media [--sample] [--cases ...]`. It
  goes through the same rate limit, budget and receipts as the agent (`media:<ad_id>`). With
  `--offline` it only reads the cache.
- The agent tool `inspect_creative(ad_id)` returns the cached description, or
  `status: not_described` with the copy and CTA. It also returns the ad's video segment rows with
  `MM:SS–MM:SS` windows.
- Survey of the media and of how the samples cite creatives: `python code/scripts/survey_media.py`
  (notes in `docs/media_notes.md`).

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
