# output.csv format

Sources:

- `problem_statement.md` ("Required Output")
- `dataset/output_json.md`
- `SUBMISSION.md` ("Output CSV")
- a survey of `dataset/sample_output.csv`: 37 rows, reproduced by `python code/scripts/survey_output.py`

This contract is implemented in `code/agent/plan.py` (model and JSON Schema), `code/agent/writer.py` and `code/agent/validate.py`.

## File

- The header is exactly the header of `dataset/output.csv`, in that order:
  `case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`
- There is exactly one record per scored `case_id`, with no extras. Rows follow the order of the request file.
- Encoding is UTF-8 with LF line endings. The template itself uses CRLF; the submission rules ask for LF.
- Every `_json` cell is compact, single-line JSON: an **array of objects**, or `[]` when there are none.
- `unallocated_budget_usd` is a bare number. In all 37 samples it is a whole number, such as `15`.
- `rationale` is non-empty plain text. The longest sample is 256 characters.

## null, 0 and []

| use | meaning |
| --- | --- |
| `[]` | no entries in that column. Samples: allocations empty in 2/37 rows, creative recommendations in 30/37, comparisons in 30/37. Decision metrics and evidence refs are never empty. |
| `null` | a pending or undefined value: `secondary.value` and `meets_limit` when pending (64 rows), and `comparison_id` of a proposed test (7) |
| `0` | a measured zero, never a stand-in for "missing" |

## allocations_json

59 entries, in 35 rows.

| key | type | required |
| --- | --- | --- |
| `ad_variant_id` | string (`ad_N`) | yes |
| `scope.scope_id` | string (`scope_N`) | yes |
| `allocation_usd` | number ≥ 0; an integer in every sample | yes |

## decision_metrics_json

270 entries, in all 37 rows: one per (ad, eligible scope) with a delivery.

| key | type | required | values seen |
| --- | --- | --- | --- |
| `ad_variant_id` | string | yes | |
| `scope.scope_id` | string | yes | |
| `spend_usd` | number | optional (266 entries) | |
| `qualifying_outcomes` | integer | optional (266 entries) | |
| `primary.name` | string | yes | equals the request `objective`: cost_per_outcome 244, net_value 16, max_confirmed_outcomes 10 |
| `primary.value` | number \| null | yes | float for USD; integer for `count` |
| `primary.unit` | string | yes | `USD` 260, `count` 10 |
| `primary.status` | string | yes | `confirmed` 270 |
| `secondary.name` | string | yes | equals the request `secondary_metric` |
| `secondary.value` | number \| null | yes | float 206, null 64 |
| `secondary.unit` | string | yes | `percent` 270 |
| `secondary.status` | string | yes | `confirmed` 206, `pending` 64 |
| `secondary.operator` | string | yes | equals the request: `<=` 236, `>=` 34 |
| `secondary.limit` | number | yes | equals the request `secondary_limit_pct` (written as 10 or 10.0) |
| `secondary.meets_limit` | bool \| null | yes | true 110, false 96, null 64 |
| `secondary.numerator`, `secondary.denominator` | integer | optional (4 entries) | |

Allowed statuses, from output_json.md: `confirmed`, `pending`, `unavailable`, `partial_window`, `projected`.
Only the first two appear in the samples.

## creative_recommendations_json

7 entries, in 7 rows.

| key | type | required |
| --- | --- | --- |
| `ad_variant_id` | string \| null (null for a new idea with no base variant) | yes |
| `element` | string | yes |
| `proposed_change` | string | yes |
| `reference` | string (a timestamp, image detail or line of copy) | optional (5) |
| `reason` | string | optional (4) |
| `source_id` | string (a cited record ID) | optional (4) |

## comparisons_json

9 entries, in 7 rows: 2 `analyzed`, 7 `proposed`.

| key | type | required |
| --- | --- | --- |
| `status` | `analyzed` \| `proposed` | yes |
| `comparison_id` | string (an `ab_tests` ID) for analyzed; `null` for proposed | yes |
| `arms` | list of strings: recorded arm IDs for analyzed, short names for proposed | yes |
| `varied` | list of strings | yes |
| `held_fixed` | list of strings | yes |
| `finding` | string | analyzed (2) |
| `decision_rule` | string | proposed (7) |
| `estimated_cost_usd` | number | optional, when the request gives prices (2) |
| `available_for_test_usd` | number | optional, same (2) |
| `fits_budget` | bool | optional, same (2) |
| `fits_deadline` | bool | optional, only when the request gives a result deadline (0 in the samples) |

output_json.md also allows sample sizes, timing, forecasts and uncertainty fields "when the request calls for them".
The schema therefore allows extra keys on comparison and metric objects.

## evidence_refs_json

752 entries; every row has at least one.

| key | type | required |
| --- | --- | --- |
| `source_id` | string | yes |
| `detail` | string | yes |

`source_id` kinds seen: secondary-report 270, outcome-report 269, delivery 78, scope 67, case 37 (the request's own `case_id`), ad 15, ad-limit 10, video-segment 4, ab-test 2.
The validator accepts any ID that exists in the dataset: request `case_id`, `campaign_id`, scope, delivery, ad, outcome or secondary report, ad limit, A/B comparison, arm, or video segment.
A dated record must be dated on or before the case's `as_of`. That means `reported_on` for reports, limits, tests and segments, and `delivery_date` for deliveries.
