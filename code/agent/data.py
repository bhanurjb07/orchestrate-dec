"""Read-only data access layer with an explicit as_of cutoff split.

Code here applies only unambiguous rules: joins, date comparisons and eligibility flags.
Natural-language fields (question, brief, ad_limits.reason, measurement_definition,
ab_tests prose) are passed through verbatim for the agent to interpret.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Generic, Iterable, TypeVar

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "dataset"
REQUEST_FILES = {"scored": "marketing_requests.csv", "sample": "sample_marketing_requests.csv"}
BRIEF_ID = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")  # markdown layout, not a business rule

T = TypeVar("T")


# ---------- parsing helpers ----------

def _date(value: str | None) -> date | None:
    """Parse an ISO date, keeping None/empty as None."""
    return date.fromisoformat(value) if value else None


def _float(value: str | float | None) -> float | None:
    """Parse a number, keeping None/empty as None."""
    return None if value is None or value == "" else float(value)


def _bool(value: int | None) -> bool | None:
    """Map a 0/1/NULL flag to False/True/None."""
    return None if value is None else bool(value)


# ---------- records ----------

@dataclass(frozen=True)
class Request:
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date | None
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    source: str  # "scored" or "sample"


@dataclass(frozen=True)
class Scope:
    scope_id: str
    case_id: str | None
    country: str | None
    region: str | None
    audience: str | None
    platform: str | None
    channel: str | None
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: bool | None
    max_spend_usd: float | None


@dataclass(frozen=True)
class Delivery:
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: date
    impressions: int | None
    clicks: int | None
    interactions: int | None
    video_starts: int | None
    spend_usd: float


@dataclass(frozen=True)
class Ad:
    ad_id: str
    campaign_id: str
    ad_copy: str
    cta: str | None
    media_path: str | None
    ad_source: str
    brand: str | None


@dataclass(frozen=True)
class OutcomeReport:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: int | None
    reported_on: date
    settles_on: date | None
    measurement_definition: str | None


@dataclass(frozen=True)
class SecondaryReport:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int | None
    reported_on: date
    settles_on: date | None


@dataclass(frozen=True)
class AdLimit:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: date
    reported_on: date
    reason: str | None


@dataclass(frozen=True)
class AbArm:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str | None
    changed_element: str | None
    held_fixed: str | None
    reported_on: date


@dataclass(frozen=True)
class VideoSegment:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int | None
    playbacks_at_end: int | None
    cta_clicks: int | None
    reported_on: date


# ---------- cutoff splits ----------

@dataclass(frozen=True)
class CutoffSplit(Generic[T]):
    """Records known by as_of (`visible`) and records reported later (`after_cutoff`)."""
    visible: tuple[T, ...]
    after_cutoff: tuple[T, ...]


@dataclass(frozen=True)
class AdLimitSplit:
    """Ad limits by status at as_of; the three groups are disjoint."""
    in_force: tuple[AdLimit, ...]
    future_effective: tuple[AdLimit, ...]
    reported_after_cutoff: tuple[AdLimit, ...]


def split_reports(records: Iterable[T], as_of: date) -> CutoffSplit[T]:
    """Split records on reported_on <= as_of (inclusive)."""
    records = list(records)
    return CutoffSplit(
        visible=tuple(r for r in records if r.reported_on <= as_of),
        after_cutoff=tuple(r for r in records if r.reported_on > as_of),
    )


def split_limits(limits: Iterable[AdLimit], as_of: date) -> AdLimitSplit:
    """Split ad limits into in force, known-but-future, and not yet reported."""
    limits = list(limits)
    known = [l for l in limits if l.reported_on <= as_of]
    return AdLimitSplit(
        in_force=tuple(l for l in known if l.effective_on <= as_of),
        future_effective=tuple(l for l in known if l.effective_on > as_of),
        reported_after_cutoff=tuple(l for l in limits if l.reported_on > as_of),
    )


@dataclass(frozen=True)
class PeerEvidence:
    """Peer ads for the client's campaign and everything delivered by them."""
    ads: tuple[Ad, ...]
    scopes: tuple[Scope, ...]
    deliveries: tuple[Delivery, ...]
    outcome_reports: CutoffSplit[OutcomeReport]
    secondary_reports: CutoffSplit[SecondaryReport]
    video_segments: CutoffSplit[VideoSegment]


@dataclass(frozen=True)
class CaseEvidence:
    """Everything reachable from one request, split at its as_of date."""
    request: Request
    brief: str | None
    scopes: tuple[Scope, ...]
    deliveries: tuple[Delivery, ...]
    ads: tuple[Ad, ...]
    outcome_reports: CutoffSplit[OutcomeReport]
    secondary_reports: CutoffSplit[SecondaryReport]
    ad_limits: AdLimitSplit
    ab_arms: CutoffSplit[AbArm]
    video_segments: CutoffSplit[VideoSegment]
    peers: PeerEvidence

    @property
    def eligible_scopes(self) -> tuple[Scope, ...]:
        """Scopes flagged eligible = 1."""
        return tuple(s for s in self.scopes if s.eligible is True)


# ---------- dataset ----------

class Dataset:
    """Loads the whole dataset once, read-only, and answers per-case queries."""

    def __init__(self, root: Path | str = DEFAULT_DATASET) -> None:
        self.root = Path(root)
        self.requests = self._load_requests()
        self.briefs = self._load_briefs()
        self.scopes = {s.scope_id: s for s in self._rows("case_scopes", self._scope)}
        self.ads = {a.ad_id: a for a in self._rows("ads", self._ad)}
        self.deliveries = {d.delivery_id: d for d in self._rows("delivery_report", self._delivery)}
        self._outcomes = _group(self._rows("outcome_reports", self._outcome), "delivery_id")
        self._secondary = _group(self._rows("secondary_reports", self._secondary_row), "delivery_id")
        self._arms = _group(self._rows("ab_tests", self._arm), "delivery_id")
        self._segments = _group(self._rows("video_segment_metrics", self._segment), "delivery_id")
        self._limits = _group(self._rows("ad_limits", self._limit), "scope_id")
        self._scopes_by_case = _group(self.scopes.values(), "case_id")
        self._deliveries_by_scope = _group(self.deliveries.values(), "scope_id")
        self._deliveries_by_ad = _group(self.deliveries.values(), "ad_id")

    # --- loading ---

    def _rows(self, table: str, build: Callable[[sqlite3.Row], T]) -> list[T]:
        """Read every row of `table` from <table>.sqlite in read-only mode."""
        uri = f"{(self.root / f'{table}.sqlite').resolve().as_uri()}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        try:
            con.row_factory = sqlite3.Row
            return [build(r) for r in con.execute(f'SELECT * FROM "{table}"')]
        finally:
            con.close()

    def _load_requests(self) -> dict[str, Request]:
        """Load both request CSVs, rejecting duplicate case IDs."""
        requests: dict[str, Request] = {}
        for source, name in REQUEST_FILES.items():
            path = self.root / name
            if not path.exists():
                continue
            with open(path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row["case_id"] in requests:
                        raise ValueError(f"duplicate case_id {row['case_id']} in {name}")
                    requests[row["case_id"]] = self._request(row, source)
        return requests

    def _load_briefs(self) -> dict[str, str]:
        """Index campaign_briefs/*.md by the Campaign ID written inside each file."""
        briefs: dict[str, str] = {}
        for path in sorted((self.root / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = BRIEF_ID.search(text)
            if match:
                briefs[match.group(1)] = text
        return briefs

    # --- row builders ---

    @staticmethod
    def _request(row: dict[str, str], source: str) -> Request:
        """Build a Request from a CSV row."""
        return Request(
            case_id=row["case_id"], campaign_id=row["campaign_id"], question=row["question"],
            as_of=_date(row["as_of"]), decision_deadline=_date(row["decision_deadline"]),
            budget_usd=float(row["budget_usd"]), objective=row["objective"],
            success_event=row["success_event"],
            outcome_value_usd=_float(row["outcome_value_usd"]),
            incentive_cost_usd=_float(row["incentive_cost_usd"]),
            secondary_metric=row["secondary_metric"],
            secondary_operator=row["secondary_operator"],
            secondary_limit_pct=float(row["secondary_limit_pct"]), source=source,
        )

    @staticmethod
    def _scope(r: sqlite3.Row) -> Scope:
        """Build a Scope from a case_scopes row."""
        return Scope(
            scope_id=r["scope_id"], case_id=r["case_id"], country=r["country"], region=r["region"],
            audience=r["audience"], platform=r["platform"], channel=r["channel"],
            device=r["device"], os=r["os"], language=r["language"], age_band=r["age_band"],
            eligible=_bool(r["eligible"]), max_spend_usd=_float(r["max_spend_usd"]),
        )

    @staticmethod
    def _ad(r: sqlite3.Row) -> Ad:
        """Build an Ad from an ads row."""
        return Ad(ad_id=r["ad_id"], campaign_id=r["campaign_id"], ad_copy=r["ad_copy"],
                  cta=r["cta"], media_path=r["media_path"], ad_source=r["ad_source"],
                  brand=r["brand"])

    @staticmethod
    def _delivery(r: sqlite3.Row) -> Delivery:
        """Build a Delivery from a delivery_report row."""
        return Delivery(
            delivery_id=r["delivery_id"], scope_id=r["scope_id"], ad_id=r["ad_id"],
            delivery_date=_date(r["delivery_date"]), impressions=r["impressions"],
            clicks=r["clicks"], interactions=r["interactions"], video_starts=r["video_starts"],
            spend_usd=float(r["spend_usd"]),
        )

    @staticmethod
    def _outcome(r: sqlite3.Row) -> OutcomeReport:
        """Build an OutcomeReport from an outcome_reports row."""
        return OutcomeReport(
            report_id=r["report_id"], delivery_id=r["delivery_id"], event=r["event"],
            stage=r["stage"], count=r["count"], reported_on=_date(r["reported_on"]),
            settles_on=_date(r["settles_on"]), measurement_definition=r["measurement_definition"],
        )

    @staticmethod
    def _secondary_row(r: sqlite3.Row) -> SecondaryReport:
        """Build a SecondaryReport from a secondary_reports row."""
        return SecondaryReport(
            report_id=r["report_id"], delivery_id=r["delivery_id"], metric=r["metric"],
            numerator=r["numerator"], denominator=r["denominator"], window_days=r["window_days"],
            reported_on=_date(r["reported_on"]), settles_on=_date(r["settles_on"]),
        )

    @staticmethod
    def _limit(r: sqlite3.Row) -> AdLimit:
        """Build an AdLimit from an ad_limits row."""
        return AdLimit(
            limit_id=r["limit_id"], scope_id=r["scope_id"], ad_id=r["ad_id"],
            max_spend_usd=_float(r["max_spend_usd"]), remaining_capacity=r["remaining_capacity"],
            effective_on=_date(r["effective_on"]), reported_on=_date(r["reported_on"]),
            reason=r["reason"],
        )

    @staticmethod
    def _arm(r: sqlite3.Row) -> AbArm:
        """Build an AbArm from an ab_tests row."""
        return AbArm(
            comparison_id=r["comparison_id"], arm_id=r["arm_id"], delivery_id=r["delivery_id"],
            assignment_method=r["assignment_method"], changed_element=r["changed_element"],
            held_fixed=r["held_fixed"], reported_on=_date(r["reported_on"]),
        )

    @staticmethod
    def _segment(r: sqlite3.Row) -> VideoSegment:
        """Build a VideoSegment from a video_segment_metrics row."""
        return VideoSegment(
            segment_report_id=r["segment_report_id"], delivery_id=r["delivery_id"],
            segment_start_ms=r["segment_start_ms"], segment_end_ms=r["segment_end_ms"],
            playbacks_at_start=r["playbacks_at_start"], playbacks_at_end=r["playbacks_at_end"],
            cta_clicks=r["cta_clicks"], reported_on=_date(r["reported_on"]),
        )

    # --- queries ---

    def case_evidence(self, case_id: str) -> CaseEvidence:
        """Return all evidence reachable from one request, split at its as_of."""
        request = self.requests[case_id]
        as_of = request.as_of
        scopes = _sort(self._scopes_by_case.get(case_id, []), "scope_id")
        deliveries = _sort(self._collect(self._deliveries_by_scope, [s.scope_id for s in scopes]),
                           "delivery_id")
        ids = [d.delivery_id for d in deliveries]
        limits = self._collect(self._limits, [s.scope_id for s in scopes])
        return CaseEvidence(
            request=request,
            brief=self.briefs.get(request.campaign_id),
            scopes=scopes,
            deliveries=deliveries,
            ads=_sort({self.ads[d.ad_id] for d in deliveries}, "ad_id"),
            outcome_reports=split_reports(_sort(self._collect(self._outcomes, ids), "report_id"), as_of),
            secondary_reports=split_reports(_sort(self._collect(self._secondary, ids), "report_id"), as_of),
            ad_limits=split_limits(_sort(limits, "limit_id"), as_of),
            ab_arms=split_reports(self._collect(self._arms, ids), as_of),
            video_segments=split_reports(_sort(self._collect(self._segments, ids), "segment_report_id"), as_of),
            peers=self._peer_evidence(request),
        )

    def _peer_evidence(self, request: Request) -> PeerEvidence:
        """Peer ads share the client's campaign_id; their scopes have no case_id."""
        ads = _sort((a for a in self.ads.values()
                     if a.campaign_id == request.campaign_id and a.ad_source == "peer"), "ad_id")
        deliveries = _sort(self._collect(self._deliveries_by_ad, [a.ad_id for a in ads]), "delivery_id")
        ids = [d.delivery_id for d in deliveries]
        return PeerEvidence(
            ads=ads,
            scopes=_sort({self.scopes[d.scope_id] for d in deliveries}, "scope_id"),
            deliveries=deliveries,
            outcome_reports=split_reports(self._collect(self._outcomes, ids), request.as_of),
            secondary_reports=split_reports(self._collect(self._secondary, ids), request.as_of),
            video_segments=split_reports(self._collect(self._segments, ids), request.as_of),
        )

    def segment_windows(self, media_path: str) -> list[tuple[int, int]]:
        """Distinct (start_ms, end_ms) video segment windows on deliveries of every ad that uses this
        media file. Timing only, no metrics, so the same windows serve every case and cutoff."""
        ads = [a.ad_id for a in self.ads.values() if a.media_path == media_path]
        windows = {(s.segment_start_ms, s.segment_end_ms) for ad_id in ads
                   for d in self._deliveries_by_ad.get(ad_id, ()) for s in self._segments.get(d.delivery_id, ())}
        return sorted(windows)

    def comparisons(self) -> dict[str, tuple[AbArm, ...]]:
        """All A/B arms grouped by comparison_id."""
        arms = [arm for group in self._arms.values() for arm in group]
        return {cid: tuple(a) for cid, a in _group(arms, "comparison_id").items()}

    def record_dates(self) -> dict[str, date | None]:
        """Every citable record ID mapped to its date (None when the record has no date)."""
        index: dict[str, date | None] = {}
        index.update({cid: None for cid in self.requests})
        index.update({r.campaign_id: None for r in self.requests.values()})
        index.update({a.campaign_id: None for a in self.ads.values()})
        index.update({sid: None for sid in self.scopes})
        index.update({aid: None for aid in self.ads})
        index.update({d.delivery_id: d.delivery_date for d in self.deliveries.values()})
        for group in (self._outcomes, self._secondary):
            index.update({r.report_id: r.reported_on for rs in group.values() for r in rs})
        index.update({s.segment_report_id: s.reported_on for ss in self._segments.values() for s in ss})
        index.update({l.limit_id: l.reported_on for ls in self._limits.values() for l in ls})
        for cid, arms in self.comparisons().items():
            index[cid] = max(a.reported_on for a in arms)
            index.update({a.arm_id: None for a in arms})  # arm IDs repeat across comparisons
        return index

    @staticmethod
    def _collect(index: dict[str, list[T]], keys: Iterable[str]) -> list[T]:
        """Concatenate index entries for the given keys."""
        return [item for key in keys for item in index.get(key, [])]


def _group(records: Iterable[T], attr: str) -> dict[str, list[T]]:
    """Group records into lists keyed by one attribute."""
    groups: dict[str, list[T]] = defaultdict(list)
    for record in records:
        groups[getattr(record, attr)].append(record)
    return dict(groups)


def _sort(records: Iterable[T], attr: str) -> tuple[T, ...]:
    """Return records as a tuple sorted by the numeric suffix of an ID attribute."""
    def key(record: T) -> tuple[str, int]:
        prefix, _, number = str(getattr(record, attr)).rpartition("_")
        return (prefix, int(number)) if number.isdigit() else (str(getattr(record, attr)), 0)
    return tuple(sorted(records, key=key))
