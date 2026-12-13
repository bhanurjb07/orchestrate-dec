# Data notes: HackerRank Orchestrate, December 2026

These notes come from `code/scripts/explore.py` and a hand trace of three sample cases.
Every formula is labelled **confirmed on case_X** (reproduces the worked plan in
`dataset/sample_output.csv`) or **hypothesis** (not yet checked against a worked plan).
"All 37 samples" means a throwaway script recomputed the field for every row of
`sample_output.csv` and got the same value each time.

Reproduce the raw views with:

```
python code/scripts/explore.py            # schemas, row counts, 3 example rows
python code/scripts/explore.py --joins    # join-key coverage
python code/scripts/explore.py --case case_01
python code/scripts/explore.py --nl-values   # regenerates docs/natural_language_values.md
```

The agent reads the data through `code/agent/data.py`: `Dataset(root).case_evidence(case_id)`.
It never drops records reported after `as_of`. Each report collection is split into `visible` and
`after_cutoff`, and ad limits are split into `in_force`, `future_effective` and `reported_after_cutoff`.

## 1. Inputs

### Request files

`marketing_requests.csv` (500 scored) and `sample_marketing_requests.csv` (37) share these columns:

| column | notes |
| --- | --- |
| `case_id` | Links to `case_scopes.case_id`. The scored and sample sets share no case_id. |
| `campaign_id` | Links to `ads.campaign_id` and to a brief in `campaign_briefs/*.md`, matched by the `Campaign ID` line inside the brief. |
| `question` | Free text. Often holds extra rules: closed markets, test prices, per-ad contribution terms, required spending order. |
| `as_of` | Evidence cutoff date (ISO). |
| `decision_deadline` | When the decision must be made. Used for test timing. |
| `budget_usd` | Whole dollars in every row. |
| `objective` | `cost_per_outcome`, `net_value` or `max_confirmed_outcomes`. |
| `success_event` | Equals the `event` of the `stage='outcome'` rows for this case's deliveries. Each case has exactly one outcome event (checked on all 500). |
| `outcome_value_usd` | Value per outcome. Set only for some `net_value` cases. |
| `incentive_cost_usd` | Set for 10 scored `net_value` cases and no samples. |
| `secondary_metric`, `secondary_operator`, `secondary_limit_pct` | The secondary limit. Equals `secondary_reports.metric` for this case's deliveries. |

### Distinct values

| field | scored (500) | samples (37) |
| --- | --- | --- |
| `objective` | cost_per_outcome 418, net_value 52, max_confirmed_outcomes 30 | cost_per_outcome 34, net_value 2, max_confirmed_outcomes 1 |
| `secondary_operator` | `<=` 490, `>=` 10 | `<=` 33, `>=` 4 |
| `net_value` value source | outcome_value_usd 36, incentive_cost_usd only 10, neither 6 | outcome_value_usd 2 |

`secondary_metric` takes 33 distinct values in the scored set:

- **Failure, return and cancellation rates**, used with `<=`: seven_day_uninstall_rate (32), failed_guide_delivery_rate (30), late_gift_fulfillment_rate (20), late_gift_delivery_rate (20), coastal_collection_return_rate (20), stock_related_cancellation_rate (18), invalid_campaign_code_rate (18), first_order_delivery_failure_rate (18), eligible_fold8_return_rate, two_channel_publication_failure_rate, kit_eligibility_rejection_rate, number_transfer_failure_rate, first_sandbox_publish_failure_rate, paid_pickup_cancellation_rate, install_eligibility_rejection_rate, first_exercise_test_failure_rate, eligible_air_monarch_iv_return_rate, eligible_soundgear_clips_return_rate, featured_bar_substitution_rate, live_mode_misrouting_rate, dealer_no_show_rate, eligible_case_return_rate, invalid_estimate_rate, substitution_rate, post_publish_verification_failure_rate (16 each), rejected_eligible_area_claim_rate, qualified_demo_no_show_rate, workflow_verification_failure_rate (14 each).
- **Share and success rates**, used with `>=`: approved_poster_share_of_qr_entries, correct_practice_org_share_of_workflow_starts, target_company_share_of_booked_demos, intended_audience_share_of_delivered_guides, first_attempt_assigned_test_link_share (2 each).

The samples use 30 metric names. Several are spelled differently from the scored set, for example
`kit_request_rejection_rate` in the samples and `kit_eligibility_rejection_rate` in the scored set.
Code must read the metric name from the request and never assume it.

## 2. Table schemas

| file / table | rows | columns (PK in bold) |
| --- | --- | --- |
| `case_scopes` | 1239 | **scope_id**, case_id, country, region, audience, platform, channel, device, os, language, age_band, eligible, max_spend_usd |
| `delivery_report` | 2155 | **delivery_id**, scope_id, delivery_date, impressions, clicks, interactions, video_starts, spend_usd, ad_id |
| `ads` | 221 | **ad_id**, campaign_id, ad_copy, cta, media_path, ad_source (`campaign` 207 / `peer` 14), brand |
| `outcome_reports` | 4571 | **report_id**, delivery_id, event, stage (`funnel` / `outcome`), count, reported_on, settles_on, measurement_definition |
| `secondary_reports` | 2193 | **report_id**, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on |
| `ab_tests` | 210 | **comparison_id, arm_id, delivery_id**, assignment_method, changed_element, held_fixed, reported_on |
| `ad_limits` | 792 | **limit_id**, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason |
| `video_segment_metrics` | 594 | **segment_report_id**, delivery_id, segment_start_ms, segment_end_ms, playbacks_at_start, playbacks_at_end, cta_clicks, reported_on |

Value notes:

- `case_scopes.eligible` is 1, 0 or NULL. NULL marks the 45 **peer scopes**. They have `case_id` NULL and carry only peer-ad deliveries.
- `max_spend_usd` is NULL for every ineligible scope. In the scored set it is also NULL for 80 eligible scopes, which never happens in the samples. It is 0 for 20 scored and 9 sample scopes. Example: case_03 Twin Cities, where "the buy has ended".
- `video_starts` is NULL for non-video ads. `media_path` is `''` for text-only ads such as ad_12.
- `ab_tests`: 84 comparisons have 2 arms and 14 have 3. `changed_element`, `held_fixed` and `assignment_method` are prose.
- `secondary_reports.denominator` is never 0. `window_days` is mostly 3 or 7, with a range of 2 to 8.

## 3. Join keys

```
request.case_id ─► case_scopes.case_id ─► scope_id ─► delivery_report.scope_id
delivery_report.ad_id ─► ads.ad_id
delivery_report.delivery_id ─► outcome_reports / secondary_reports / video_segment_metrics / ab_tests
ad_limits (scope_id, ad_id) ─► case_scopes.scope_id + ads.ad_id
request.campaign_id ─► ads.campaign_id (campaign and peer ads) and the brief's "Campaign ID"
```

Coverage from `explore.py --joins`: every child key finds its parent. All 500 scored and 37 sample cases have scopes.

- Peer evidence does **not** come through `case_id`. Peer ads carry the client's `campaign_id`, and their 45 deliveries sit in the peer scopes (case_id NULL). Reach them with `ads.campaign_id = request.campaign_id AND ad_source = 'peer'` and then `delivery_report.ad_id`. **hypothesis**: no sample plan cites a peer.
- A `(scope_id, ad_id)` pair has one delivery in every sample. 10 scored pairs have more than one.

## 4. Time-cutoff rules

| rule | status |
| --- | --- |
| A report is visible when `reported_on <= as_of`, inclusive. case_01: secondary-report_04 is dated 2026-06-05 = as_of and is used. secondary-report_05, dated 2026-06-08, is ignored. | confirmed on case_01, case_03, case_12; all 37 samples |
| Among visible reports for the same delivery and metric, the latest `reported_on` wins. | confirmed for secondary reports on all 37 samples. The samples never have two visible outcome reports for one delivery and event. The scored set has 167 such pairs, where a "signed review replacing the cumulative snapshot" appears later: **hypothesis** that the latest one wins. |
| A visible secondary report with `numerator` NULL and `settles_on > as_of` gives `status: "pending"`, `value: null`, `meets_limit: null`. | confirmed on case_01 (secondary-report_04), case_03 (secondary-report_30, _41), case_12 (secondary-report_208, _217); all 64 pending rows |
| A pending secondary blocks funding for that (ad, scope), even when its primary metric is the best. | confirmed on case_01 (Seattle ad_12), case_03 (Chicago ad_11), case_12 (ad_52) |
| An ad limit applies when `effective_on <= as_of` and `reported_on <= as_of`. With several limits for one (scope, ad), use the one with the latest `effective_on`. | confirmed on case_01 (ad-limit_01 effective = as_of, binding at $55). Samples have only 10 limits, with one per pair and none in the future. The scored set has 184 future-effective limits, 116 reported after as_of and 368 repeated pairs: **hypothesis** for those. |
| Outcome counts that are NULL with `settles_on > as_of` ("Qualification review still open") mean the primary is pending. | implemented and unit-tested; **still a hypothesis**: 62 scored rows, none in the samples. Gives 31 pending primaries across the scored pairs. |
| Delivery dates never fall after `as_of`, and `ab_tests.reported_on` is always on or before `as_of`. | checked: no filtering needed today |
| Contribution terms in the question carry their own "published and effective on" dates (case_36). | **hypothesis**: apply them only when the date is on or before as_of |

## 5. Metric formulas

Notation for one (ad, scope) pair: `spend` = Σ `delivery_report.spend_usd`; `outcomes` = Σ of the latest visible `outcome_reports.count` where `event = success_event` and `stage = 'outcome'`; `num` / `den` = Σ of the latest visible secondary numerator and denominator.

| field | formula | status |
| --- | --- | --- |
| `spend_usd` | Σ spend over the pair's deliveries | confirmed on all 270 sample rows by `check_metrics.py` (always one delivery per pair there) |
| `qualifying_outcomes` | `outcomes` as defined above | confirmed on all 270 sample rows by `check_metrics.py` |
| primary `cost_per_outcome` | `round(spend / outcomes, 2)`, unit `USD`. case_01: 72/12 = 6.0, 72/8 = 9.0, 90/15 = 6.0, 90/9 = 10.0 | confirmed on case_01; all 244 rows |
| primary `net_value` | `outcomes × outcome_value_usd − spend`, unit `USD`. case_12: 19×26 − 58 = 436, 15×26 − 61 = 329 | confirmed on case_12, case_27 (16 rows) |
| net value per $ (ranking) | `net_value / spend`. case_12: 329/61 = 5.39 vs 343/73 = 4.70 (quoted in the rationale) | confirmed on case_12 |
| `net_value` with `incentive_cost_usd` | `outcomes × (contribution − incentive) − spend`, with the contribution taken from the question text | **hypothesis**: 10 scored cases, 0 samples |
| primary `max_confirmed_outcomes` | `value = outcomes`, unit `count` | confirmed on case_03 (10 rows) |
| secondary rate | `round(num / den × 100, 2)`, unit `percent`. case_01: 3/25 = 12.0, 1/30 = 3.33. case_03: 4/21 = 19.05 | confirmed on case_01, case_03; all 206 confirmed rows |
| `meets_limit` | `rate <= limit` for `<=`, `rate >= limit` for `>=`. Pending gives `null`. case_03: 1/15 = 6.67 fails a 6% limit. | confirmed on case_03; all 206 rows, including 4 `>=` samples |
| largest tolerated count | `floor(limit% × den)`. case_03: floor(0.06 × 23) = 1 late order (the cohort logged 4) | confirmed in case_03's rationale only |
| pooled deliveries | add spend, counts, num and den, then divide | implemented and unit-tested; **still a hypothesis** against the data: 10 scored pairs, 0 samples |
| `unavailable` status | no visible report for a used delivery, a NULL value that has already settled, zero outcomes (cost per outcome), zero denominator, or a `net_value` case with no per-outcome value | implemented; **hypothesis** (no sample has one). In the scored set: 10 cost-per-outcome pairs with a final count of 0, and 32 net-value pairs whose value is only in the question. |
| `partial_window`, `projected` statuses | never appear in the samples. The engine never assigns them: it keeps `confirmed`, attaches the verbatim `measurement_definition`, and sets `needs_review=True` | left to the agent |

### Metric engine (`code/agent/metrics.py`)

`pair_metrics(evidence)` reproduces `decision_metrics_json` for **all 270 rows in the 37 samples**:
the primary value and status, the secondary value and status, and `meets_limit`. Run
`python code/scripts/check_metrics.py` to see it. It reports 270 matched, 0 differing, 0 extra and 0 missing.

How the engine works:

- It uses only `visible` reports. For each delivery it takes the latest `reported_on`; on a tie, the highest report number.
- It pools a pair's deliveries by summing before dividing, and rounds to 2 dp at the end.
- Report status:
  - `confirmed`: the value is present and settled (`settles_on` empty or ≤ as_of).
  - `pending`: the value is NULL and settles after as_of. A value that is present but settles later is also `pending`; this never occurs in the data.
  - `unavailable`: see the table above.
- Combining deliveries: any `unavailable` makes the pair `unavailable`, otherwise any `pending` makes it `pending`.
- `max_confirmed_outcomes` reports a measured 0 as `confirmed` 0, not `unavailable`.
- `needs_review` is set whenever a used report carries a `measurement_definition` (verbatim in `notes`), or something is missing. The engine does not read the text to decide whether a window is incomplete.
- `net_value`:
  - It uses `outcome_value_usd`, otherwise an optional per-ad `value_per_outcome` mapping that the agent will supply. It never parses the question.
  - When `incentive_cost_usd` is set, the engine does **not** deduct it. It adds a note, because the contribution terms in the question may already net it. The `outcomes × (contribution − incentive)` formula above stays a hypothesis for the agent to apply.

Over the 500 scored cases the engine produces 1107 pairs:

| primary status | pairs |
| --- | ---: |
| cost_per_outcome confirmed | 889 |
| cost_per_outcome pending | 28 |
| cost_per_outcome unavailable | 10 |
| net_value confirmed | 82 |
| net_value unavailable | 32 |
| net_value pending | 2 |
| max_confirmed_outcomes confirmed | 63 |
| max_confirmed_outcomes pending | 1 |

Secondary metrics: 1095 confirmed, 12 pending. 10 pairs are pooled and 178 are flagged `needs_review`.

**Still unverified against a worked plan:**

- latest-wins for superseding *outcome* reports
- pooling
- pending or unavailable primaries
- `net_value` from question-text values and incentives
- anything `partial_window` or `projected`

### Which rows go into `decision_metrics_json`

- One entry per (ad, scope) that has a delivery in an **eligible** scope (`eligible = 1`). This includes eligible scopes capped at $0. **Confirmed on all 37 samples.**
- Ineligible scopes are left out even when they have data. **Confirmed on case_03** (scope_50 and scope_111 left out) **and case_12** (scope_41 and scope_102 left out).
- Most samples add `spend_usd` and `qualifying_outcomes` beside `primary` and `secondary`. Four secondary blocks also add `numerator` and `denominator`.

## 6. Allocation, caps and budget

The rule below reproduced the allocations in **all 37 samples**, including case_01, case_03 and case_12:

1. Candidates are (ad, scope) pairs in eligible scopes with a confirmed primary and `meets_limit = true`.
2. Each candidate's cap is the lowest of: the scope's `max_spend_usd`, minus what is already booked in that scope; the effective ad limit (section 4); the budget left.
3. Rank candidates by the objective: lowest cost per outcome, highest net value per $, or highest outcomes per $.
4. Fund in rank order up to each cap. A scope can take several ads: when an ad-specific limit binds, the next-best passing ad fills the rest of the scope (case_16, case_26).
5. `unallocated_budget_usd = budget_usd − Σ allocation_usd`, from the rollout allocations alone.

Worked traces:

- **case_01** (cost_per_outcome, comparison ab-test_01, budget $180)
  - Boston (scope_110, cap $70): the video ad_13 costs $6 per order but 3/25 = 12% uninstalls fails the 10% limit. Text ad_12 costs $9 and passes at 4%. ad-limit_01 caps ad_12 at $55, so the allocation is **$55**.
  - Seattle (scope_29, cap $110): video ad_13 costs $6 and passes at 3.33%. Text ad_12's uninstall report is pending (settles 06-08, after as_of), so it is excluded. ad_13 gets **$110**.
  - Unallocated: 180 − 165 = **15**.
  - The comparison finding quotes both arms ($6 / 12% vs $9 / 4%). The proposed test cites video-segment_02 (3000–4000 ms) as "00:03–00:04". `remaining_capacity = 12` in ad-limit_01 does not bind here.
- **case_03** (max_confirmed_outcomes, budget $185)
  - Twin Cities scope_115 is eligible with cap $0, so it gets nothing.
  - Chicago scope_76 (cap $73): only ad_06 passes (1/24 = 4.17%). ad_08 has more units (19) but fails at 4/23 = 17.39%. ad_11 is pending. ad_06 gets **$73**.
  - Unallocated: **112**.
- **case_12** (net_value at $26 per order, budget $125)
  - Passing ad_53 ranks first in both scopes.
  - Midwest scope_101: 5.39 per $, funded to its $75 cap.
  - Northeast scope_46: 4.70 per $, gets the remaining **$50** (cap $89).
  - Unallocated: **0**. Allocations are listed in funding order, Midwest first, matching the requested reservation order (**hypothesis** that order matters).

Proposed-test feasibility (confirmed on case_636, case_637):
`estimated_cost_usd = per-arm price × number of arms (+ fees)`; `available_for_test_usd` = the unallocated rollout budget; `fits_budget = estimated ≤ available`.
case_636: 2 × $25 = 50 ≤ 60 gives true. case_637: 50 > 30 gives false.

Formatting seen in the samples: allocations and unallocated amounts are whole numbers, because every budget and cap is whole. Metric values are floats rounded to 2 dp. Pending values are JSON `null`. JSON cells are compact, single-line arrays.

## 7. Natural-language rules in the data

Some rules live only in free text. Code does not parse them. It applies only the unambiguous rules
(joins, date cutoffs, eligibility flags, arithmetic) and passes these fields through **verbatim**
to the LLM agent, which interprets them and cites them. `agent/data.py` keeps every raw text field
unmodified. The fields are:

- `ad_limits.reason`
- `outcome_reports.measurement_definition`
- `ab_tests.changed_element`, `held_fixed` and `assignment_method`
- the request `question`
- the campaign brief

The full verbatim list of distinct values with row counts is generated into
[`natural_language_values.md`](natural_language_values.md) by `python code/scripts/explore.py --nl-values`.
It has 263 distinct `reason` values across 792 limits and 166 distinct `measurement_definition` values
across 522 rows; the other 4049 outcome rows have NULL. The frequent values, verbatim:

**`ad_limits.reason`** (values on 10 or more rows; the long tail is 253 values on 1–4 rows each):

| rows | reason |
| ---: | --- |
| 68 | Current signed spend clearance for this placement. |
| 68 | Placement approval for this variant and segment. |
| 60 | Current approved ceiling for this delivery line. |
| 34 | Approved local backup capacity. |
| 34 | Earlier provisional allocation limit. |
| 34 | Next allocation window after the current booking closes. |
| 20 | Provisional clearance before the placement review. |
| 20 | Revised placement clearance after the next inventory check. |
| 16 | Signed placement clearance for the current rollout. |
| 10 | Earlier provisional booking quote. The signed quote supersedes it. |

The long tail matters more than its size suggests. Examples:

- Many values start with "Next booking proposal. Different slot requirements after this report becomes visible." and then state a **creative condition**, such as "viewers must see …", a maximum 4-second slot, or English-only body copy.
- Some state **test prices and timing**: a per-arm media floor, a one-time readout fee, recipients per arm and per day, and review days.
- Others say a creative is **not bookable**, for example "The creative names the other market's parlour."

Whether a limit applies to today's buy can depend on this text and not only on the dates.
The date split (`in_force` / `future_effective` / `reported_after_cutoff`) is therefore a starting point for the agent, not the decision.

**`outcome_reports.measurement_definition`** (values on 7 or more rows):

| rows | stage | definition |
| ---: | --- | --- |
| 60 | outcome | Final attributed outcome for the randomized placement pilot. Deduplicated within the assignment roster and counted under the campaign’s qualifying outcome rule. |
| 60 | outcome | Final unique qualifying outcomes after reconciliation. |
| 60 | outcome | Qualification review still open for this cohort. |
| 28 | funnel | Tracked starts of the next step in the peer exercise. |
| 20 | funnel | Dashboard placeholder. The signed qualifying outcome report controls the decision. |
| 19 | funnel | Session denominator for this dashboard. The final day is incomplete. |
| 7 | funnel | Paid outbound clicks. Reporting window 2026-12-03 through 2026-12-09. |

The long tail is mostly per-campaign event definitions, such as "A merchant received its first verified payment.", and
"Signed review replacing the cumulative snapshot. Exclusions include …" (the superseding reports in open question 5).
Whether a definition matches the request's qualifying outcome, and whether a value is final, partial or
superseded, is for the agent to judge. Code only surfaces the text beside the counts.

## 8. Open questions

1. **Statuses never seen in the samples.** When should a value be `partial_window`, `unavailable` or `projected`?
   - Likely triggers: a funnel row marked "final day is incomplete", NULL outcome counts with "qualification review still open" (62 scored rows), and secondary reports whose `window_days` has not elapsed by as_of.
   - We don't know whether a pending *primary* blocks funding the way a pending secondary does.
2. **Eligible scopes with `max_spend_usd` NULL** (80 scored, 0 samples). Is the scope uncapped (budget only), or not bookable?
   **Answer (hypothesis):** no scope cap is recorded. Treat the scope as limited only by budget and ad limits, and flag it in the plan.
3. **Several ad limits per (scope, ad)** (368 scored rows; reasons like "provisional", "signed", "revised", "next window", "superseded"). Is "latest `effective_on` ≤ as_of" right, or should a *signed* limit override a later provisional one? Limits with future `effective_on` probably matter only for test timing or later windows.
4. **`remaining_capacity`** (17 scored, 1 sample where it does not bind). Is it an outcome-unit capacity that should cap spend at roughly `capacity × cost per outcome`?
5. **Superseding outcome reports** (167 scored delivery/event pairs). Does a later "signed review" replace an earlier cumulative snapshot even when its count is lower? We assume yes: latest visible wins.
6. **Pooling.** For the 10 scored (scope, ad) pairs with more than one delivery, and for multi-delivery A/B arms, should spend and counts be summed into one metric row, or reported per delivery?
7. **`net_value` without `outcome_value_usd`** (16 scored). The per-ad contribution is in the question text, sometimes with its own effective date. With an incentive, is it `contribution − incentive` per outcome?
8. **`max_confirmed_outcomes` ranking.** Is it outcomes per $ or raw outcomes? Only one sample (case_03) exists, and a single passing candidate decides it.
9. **Ineligible-scope evidence.** Metrics for ineligible scopes are left out of `decision_metrics_json`. Should they still be cited in `comparisons_json` or `evidence_refs_json` when the question asks about them (for example "show why the city name alone gives the wrong answer", case_02)?
10. **Peer benchmarks.** No sample plan uses a peer ad. When is a peer comparable ("goal, audience, and measurement window")? Where should it appear: evidence_refs only, or comparisons?
11. **Ordering and ties.** Does the order of `allocations_json` matter to the scorer, and how should ties in the ranking metric be broken?
12. **Question-text overrides.** Some questions add rules the tables also encode (for example "Boston is closed for this buy" matches `eligible = 0` in case_04). Are there scored questions whose text adds a constraint *not* in the tables, such as a manual cap or a required order?
13. **Free-form extra keys.** The samples add `reason` and `source_id` in creative recommendations, and `spend_usd`, `qualifying_outcomes`, `numerator` and `denominator` in metrics. Are extra keys scored, ignored or penalised?
