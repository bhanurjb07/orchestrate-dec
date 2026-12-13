# Token usage and cost

Run: `final2`, the run that produced the submitted output.csv. Source: the per-call receipts in `usage.jsonl` (cache hits are replayed replies and are not billed).

- providers: anthropic
- models: claude-haiku-5-5
- requests (scored cases) in the run: 500
- model calls: 822 (822 agent turns, 0 media descriptions); cache hits: 1008
- input tokens: 8,381,832 (of which cache read 7,591,359, cache write 788,379)
- output tokens: 415,995 (+ thinking 0)
- total tokens: 8,797,827; average per request: 17,596
- estimated total cost: $0.3826; per request: $0.00077

## Per model

| model | calls | cache hits | input | cache read | cache write | output | thinking | total | cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| claude-haiku-5-5 | 822 | 1008 | 8,381,832 | 7,591,359 | 788,379 | 415,995 | 0 | 8,797,827 | $0.3826 |
| **total** | 822 | 1008 | 8,381,832 | 7,591,359 | 788,379 | 415,995 | 0 | 8,797,827 | $0.3826 |

## Prices

USD per 1M tokens from `config/prices.json`; input tokens include cache reads and writes, each billed at its own rate, and tiered prices are chosen per request by prompt size.

- claude-haiku-5-5: input 0.1, output 0.5, cache read 0.01, cache write 0.125; source: Anthropic pricing page (checked 2026-12-13)
