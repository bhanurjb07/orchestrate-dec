# Token usage and cost

Run: `final`, the run that produced the submitted output.csv. Source: the per-call receipts in `usage.jsonl` (cache hits are replayed replies and are not billed).

- providers: anthropic
- models: claude-haiku-5-5
- requests (scored cases) in the run: 500
- model calls: 1008 (1008 agent turns, 0 media descriptions); cache hits: 0
- input tokens: 10,273,949 (of which cache read 9,282,231, cache write 989,152)
- output tokens: 489,723 (+ thinking 0)
- total tokens: 10,763,672; average per request: 21,527
- estimated total cost: $0.4615; per request: $0.00092

## Per model

| model | calls | cache hits | input | cache read | cache write | output | thinking | total | cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| claude-haiku-5-5 | 1008 | 0 | 10,273,949 | 9,282,231 | 989,152 | 489,723 | 0 | 10,763,672 | $0.4615 |
| **total** | 1008 | 0 | 10,273,949 | 9,282,231 | 989,152 | 489,723 | 0 | 10,763,672 | $0.4615 |

## Prices

USD per 1M tokens from `config/prices.json`; input tokens include cache reads and writes, each billed at its own rate, and tiered prices are chosen per request by prompt size.

- claude-haiku-5-5: input 0.1, output 0.5, cache read 0.01, cache write 0.125; source: Anthropic pricing page (checked 2026-12-13)
