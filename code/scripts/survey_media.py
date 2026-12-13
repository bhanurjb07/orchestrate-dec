"""Survey the creative media referenced by ads.sqlite, and how the samples cite creatives.

Usage: python code/scripts/survey_media.py

Prints, for every ad with a media_path (client and peer ads): file type, size, whether the file
exists, and for videos the duration, frame size and the video_segment_metrics windows on deliveries
of that ad. Then prints every creative_recommendations entry in dataset/sample_output.csv
(element, proposed_change, reference, source_id). Reads files only; no LLM calls.
"""

from __future__ import annotations

import csv
import json
import mimetypes
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.data import DEFAULT_DATASET  # noqa: E402
from agent.frames import probe_video  # noqa: E402


def segments_by_ad(root: Path) -> dict[str, list[tuple]]:
    """(segment_report_id, delivery_id, start_ms, end_ms, reported_on) per ad_id."""
    ads_of_delivery = {d: a for d, a in sqlite3.connect(root / "delivery_report.sqlite").execute(
        "select delivery_id, ad_id from delivery_report")}
    out: dict[str, list[tuple]] = defaultdict(list)
    rows = sqlite3.connect(root / "video_segment_metrics.sqlite").execute(
        "select segment_report_id, delivery_id, segment_start_ms, segment_end_ms, reported_on "
        "from video_segment_metrics order by delivery_id, segment_start_ms")
    for row in rows:
        out[ads_of_delivery.get(row[1], "?")].append(row)
    return out


def main() -> None:
    """Print the survey."""
    root = DEFAULT_DATASET
    ads = sqlite3.connect(root / "ads.sqlite").execute(
        "select ad_id, ad_source, brand, media_path from ads where media_path is not null order by ad_id").fetchall()
    segments = segments_by_ad(root)
    kinds: Counter = Counter()
    print(f"{'ad_id':8} {'source':8} {'type':6} {'KB':>7} {'dur s':>6} {'size':>10} segments  path")
    for ad_id, source, brand, media_path in ads:
        path = root / media_path
        mime = mimetypes.guess_type(media_path)[0] or "?"
        kind = mime.split("/")[0]
        kinds[(source, kind, path.is_file())] += 1
        size_kb = f"{path.stat().st_size / 1024:.0f}" if path.is_file() else "missing"
        duration = frame = ""
        if kind == "video" and path.is_file():
            meta = probe_video(path)
            duration, frame = f"{meta['duration_s']:.1f}", "x".join(map(str, meta["size"]))
        windows = segments.get(ad_id, [])
        print(f"{ad_id:8} {source:8} {kind:6} {size_kb:>7} {duration:>6} {frame:>10} {len(windows):>8}  {media_path}")
        for seg_id, delivery_id, start, end, reported in windows:
            print(f"{'':44} {seg_id} {delivery_id} {start}-{end} ms (reported {reported})")
    print("\ncounts (source, type, file exists):", dict(kinds))

    print("\ncreative_recommendations in sample_output.csv:")
    with (root / "sample_output.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for rec in json.loads(row["creative_recommendations_json"]):
                print(json.dumps({"case_id": row["case_id"], **{k: rec.get(k) for k in (
                    "ad_variant_id", "element", "reference", "proposed_change", "source_id")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
