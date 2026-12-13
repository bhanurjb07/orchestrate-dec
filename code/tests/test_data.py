"""Tests for the read-only data layer (agent/data.py)."""

import csv
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import DEFAULT_DATASET, Dataset  # noqa: E402

SCHEMAS = {
    "case_scopes": "scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, audience TEXT,"
                   " platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT,"
                   " eligible INTEGER, max_spend_usd REAL",
    "ads": "ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT,"
           " ad_source TEXT, brand TEXT",
    "delivery_report": "delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT,"
                       " impressions INTEGER, clicks INTEGER, interactions INTEGER,"
                       " video_starts INTEGER, spend_usd REAL, ad_id TEXT",
    "outcome_reports": "report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT, stage TEXT,"
                       " count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT",
    "secondary_reports": "report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER,"
                         " denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT",
    "ad_limits": "limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, max_spend_usd REAL,"
                 " remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT",
    "ab_tests": "comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT,"
                " changed_element TEXT, held_fixed TEXT, reported_on TEXT",
    "video_segment_metrics": "segment_report_id TEXT PRIMARY KEY, delivery_id TEXT,"
                             " segment_start_ms INTEGER, segment_end_ms INTEGER,"
                             " playbacks_at_start INTEGER, playbacks_at_end INTEGER,"
                             " cta_clicks INTEGER, reported_on TEXT",
}

ROWS = {
    "case_scopes": [
        ("scope_1", "case_a", "US", "North", "aud", "Facebook", "feed", "mobile", "iOS", "en", "18+", 1, 50.0),
        ("scope_2", "case_a", "US", "South", "aud", "Facebook", "feed", "mobile", "iOS", "en", "18+", 0, None),
        ("scope_9", None, "US", "North", "aud", "Facebook", "feed", "mobile", "iOS", "en", "18+", None, None),
    ],
    "ads": [
        ("ad_1", "campaign_x", "Buy it", "Shop", "", "campaign", "Client"),
        ("ad_2", "campaign_x", "Peer copy", "Go", "media/p.jpg", "peer", "PeerCo"),
        ("ad_3", "campaign_y", "Other peer", "Go", "", "peer", "OtherCo"),
    ],
    "delivery_report": [
        ("delivery_1", "scope_1", "2026-01-01", 100, 10, 12, None, 20.0, "ad_1"),
        ("delivery_2", "scope_2", "2026-01-01", 100, 10, 12, None, 20.0, "ad_1"),
        ("delivery_9", "scope_9", "2026-01-01", 100, 10, 12, None, 30.0, "ad_2"),
        ("delivery_8", "scope_9", "2026-01-01", 100, 10, 12, None, 30.0, "ad_3"),
    ],
    "outcome_reports": [
        ("outcome-report_1", "delivery_1", "sale", "outcome", 4, "2026-01-10", None, None),
        ("outcome-report_2", "delivery_1", "sale", "outcome", 5, "2026-01-11", None, "Signed review."),
        ("outcome-report_9", "delivery_9", "sale", "outcome", 6, "2026-01-05", None, None),
    ],
    "secondary_reports": [
        ("secondary-report_1", "delivery_1", "return_rate", None, 4, 3, "2026-01-10", "2026-01-12"),
        ("secondary-report_2", "delivery_1", "return_rate", 1, 4, 3, "2026-01-12", None),
    ],
    "ad_limits": [
        ("ad-limit_1", "scope_1", "ad_1", 30.0, None, "2026-01-10", "2026-01-10", "Signed clearance."),
        ("ad-limit_2", "scope_1", "ad_1", 10.0, None, "2026-01-15", "2026-01-08", "Next window."),
        ("ad-limit_3", "scope_1", "ad_1", 5.0, None, "2026-01-11", "2026-01-11", "Revised later."),
    ],
    "ab_tests": [
        ("ab-test_1", "arm_01", "delivery_1", "Random split.", "Video vs text.", "Copy, CTA.", "2026-01-09"),
        ("ab-test_1", "arm_02", "delivery_2", "Random split.", "Video vs text.", "Copy, CTA.", "2026-01-09"),
    ],
    "video_segment_metrics": [
        ("video-segment_1", "delivery_1", 0, 3000, 100, 60, 2, "2026-01-10"),
        ("video-segment_2", "delivery_1", 3000, 6000, 60, 40, 3, "2026-01-11"),
    ],
}

REQUEST_HEADER = ["case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
                  "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
                  "secondary_metric", "secondary_operator", "secondary_limit_pct"]
REQUEST = ["case_a", "campaign_x", "Book North; South is closed.", "2026-01-10", "2026-01-12", "100",
           "cost_per_outcome", "sale", "", "", "return_rate", "<=", "10"]
BRIEF = "# Client brief\n\n- **Campaign ID** `campaign_x`\n\nVerbatim brief text.\n"


@pytest.fixture()
def tiny(tmp_path: Path) -> Dataset:
    """Build a synthetic dataset in tmp_path and load it."""
    for table, schema in SCHEMAS.items():
        con = sqlite3.connect(tmp_path / f"{table}.sqlite")
        con.execute(f"CREATE TABLE {table} ({schema})")
        marks = ",".join("?" * len(ROWS[table][0]))
        con.executemany(f"INSERT INTO {table} VALUES ({marks})", ROWS[table])
        con.commit()
        con.close()
    for name, rows in (("marketing_requests.csv", [REQUEST]), ("sample_marketing_requests.csv", [])):
        with open(tmp_path / name, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([REQUEST_HEADER, *rows])
    (tmp_path / "campaign_briefs").mkdir()
    (tmp_path / "campaign_briefs" / "some-client.md").write_text(BRIEF, encoding="utf-8")
    return Dataset(tmp_path)


def ids(records, attr: str) -> list[str]:
    """Return one ID attribute from each record."""
    return [getattr(r, attr) for r in records]


def test_request_parsed_with_dates_and_nulls(tiny: Dataset) -> None:
    req = tiny.requests["case_a"]
    assert req.as_of == date(2026, 1, 10)
    assert req.outcome_value_usd is None and req.secondary_limit_pct == 10.0
    assert req.source == "scored"
    assert req.question == "Book North; South is closed."


def test_cutoff_is_inclusive_on_as_of(tiny: Dataset) -> None:
    ev = tiny.case_evidence("case_a")
    assert ids(ev.outcome_reports.visible, "report_id") == ["outcome-report_1"]
    assert ids(ev.outcome_reports.after_cutoff, "report_id") == ["outcome-report_2"]
    assert ids(ev.secondary_reports.visible, "report_id") == ["secondary-report_1"]
    assert ids(ev.video_segments.visible, "segment_report_id") == ["video-segment_1"]
    assert ids(ev.ab_arms.visible, "arm_id") == ["arm_01", "arm_02"]


def test_after_cutoff_records_kept_not_dropped(tiny: Dataset) -> None:
    ev = tiny.case_evidence("case_a")
    late = ev.secondary_reports.after_cutoff[0]
    assert late.report_id == "secondary-report_2" and late.numerator == 1
    assert ev.outcome_reports.after_cutoff[0].measurement_definition == "Signed review."


def test_ad_limits_split_three_ways(tiny: Dataset) -> None:
    limits = tiny.case_evidence("case_a").ad_limits
    assert ids(limits.in_force, "limit_id") == ["ad-limit_1"]
    assert ids(limits.future_effective, "limit_id") == ["ad-limit_2"]
    assert ids(limits.reported_after_cutoff, "limit_id") == ["ad-limit_3"]
    assert limits.in_force[0].reason == "Signed clearance."


def test_ineligible_scopes_kept_but_flagged(tiny: Dataset) -> None:
    ev = tiny.case_evidence("case_a")
    assert [(s.scope_id, s.eligible) for s in ev.scopes] == [("scope_1", True), ("scope_2", False)]
    assert ids(ev.eligible_scopes, "scope_id") == ["scope_1"]
    assert ids(ev.deliveries, "delivery_id") == ["delivery_1", "delivery_2"]
    assert ev.scopes[1].max_spend_usd is None


def test_peers_reached_via_campaign_not_case(tiny: Dataset) -> None:
    ev = tiny.case_evidence("case_a")
    assert ids(ev.ads, "ad_id") == ["ad_1"]
    assert ids(ev.peers.ads, "ad_id") == ["ad_2"]
    assert ids(ev.peers.deliveries, "delivery_id") == ["delivery_9"]
    assert ev.peers.scopes[0].case_id is None and ev.peers.scopes[0].eligible is None
    assert ids(ev.peers.outcome_reports.visible, "report_id") == ["outcome-report_9"]


def test_brief_found_by_campaign_id_inside_file(tiny: Dataset) -> None:
    ev = tiny.case_evidence("case_a")
    assert ev.brief == BRIEF
    assert "campaign_x" in tiny.briefs and "some-client" not in tiny.briefs


def test_dataset_files_opened_read_only(tiny: Dataset) -> None:
    uri = f"{(tiny.root / 'ads.sqlite').resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM ads")
    con.close()


# ---------- integration tests on the real dataset ----------

real = pytest.mark.skipif(not (DEFAULT_DATASET / "ads.sqlite").exists(), reason="dataset/ missing")


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    """Load the real dataset once for the integration tests."""
    return Dataset()


@real
def test_case_01_secondary_split(dataset: Dataset) -> None:
    ev = dataset.case_evidence("case_01")
    assert "secondary-report_04" in ids(ev.secondary_reports.visible, "report_id")
    assert "secondary-report_05" in ids(ev.secondary_reports.after_cutoff, "report_id")
    assert "secondary-report_05" not in ids(ev.secondary_reports.visible, "report_id")


@real
def test_every_request_has_scopes(dataset: Dataset) -> None:
    sources = {r.source for r in dataset.requests.values()}
    assert sources == {"scored", "sample"} and len(dataset.requests) == 537
    missing = [cid for cid in dataset.requests if not dataset.case_evidence(cid).scopes]
    assert missing == []
