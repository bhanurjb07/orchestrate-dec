"""Read-only dataset explorer (standard library only).

Usage:
    python code/scripts/explore.py                 # schemas, row counts, 3 sample rows per table
    python code/scripts/explore.py --joins         # also check join-key coverage between tables
    python code/scripts/explore.py --case case_01  # dump every row reachable from one request

Every sqlite file is opened with mode=ro, so nothing in dataset/ can be changed.
"""

import argparse
import csv
import sqlite3
from pathlib import Path

DATASET = Path(__file__).resolve().parents[2] / "dataset"
SAMPLE_ROWS = 3
MAX_CELL = 90


def connect(db_file: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def all_tables():
    """Yield (db_file, table_name) for every table in every sqlite file."""
    for db_file in sorted(DATASET.glob("*.sqlite")):
        with connect(db_file) as con:
            names = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        for name in names:
            yield db_file, name


def short(value) -> str:
    text = repr(value)
    return text if len(text) <= MAX_CELL else text[:MAX_CELL - 3] + "..."


def describe_tables() -> None:
    for db_file, table in all_tables():
        with connect(db_file) as con:
            cols = con.execute(f'PRAGMA table_info("{table}")').fetchall()
            count = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            rows = con.execute(f'SELECT * FROM "{table}" LIMIT {SAMPLE_ROWS}').fetchall()
        print(f"\n=== {db_file.name} :: {table}  ({count} rows)")
        for c in cols:
            pk = " PK" if c["pk"] else ""
            print(f"  - {c['name']} {c['type']}{pk}")
        for i, row in enumerate(rows, 1):
            print(f"  row {i}: " + ", ".join(f"{k}={short(row[k])}" for k in row.keys()))


def column_values(db_name: str, table: str, column: str) -> set:
    with connect(DATASET / db_name) as con:
        return {r[0] for r in con.execute(f'SELECT DISTINCT "{column}" FROM "{table}"')}


def table_of(db_name: str) -> str:
    with connect(DATASET / db_name) as con:
        return con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone()[0]


def check_joins() -> None:
    """Report how many child keys find a parent, for each documented join."""
    joins = [
        ("case_scopes.sqlite", "scope_id", "delivery_report.sqlite", "scope_id"),
        ("ads.sqlite", "ad_id", "delivery_report.sqlite", "ad_id"),
        ("delivery_report.sqlite", "delivery_id", "outcome_reports.sqlite", "delivery_id"),
        ("delivery_report.sqlite", "delivery_id", "secondary_reports.sqlite", "delivery_id"),
        ("delivery_report.sqlite", "delivery_id", "video_segment_metrics.sqlite", "delivery_id"),
        ("delivery_report.sqlite", "delivery_id", "ab_tests.sqlite", "delivery_id"),
        ("case_scopes.sqlite", "scope_id", "ad_limits.sqlite", "scope_id"),
        ("ads.sqlite", "ad_id", "ad_limits.sqlite", "ad_id"),
    ]
    print("\n=== join coverage (child keys found in parent)")
    for p_db, p_col, c_db, c_col in joins:
        try:
            parent = column_values(p_db, table_of(p_db), p_col)
            child = column_values(c_db, table_of(c_db), c_col) - {None}
        except sqlite3.OperationalError as err:
            print(f"  {c_db}.{c_col} -> {p_db}.{p_col}: {err}")
            continue
        missing = child - parent
        print(f"  {c_db}.{c_col} -> {p_db}.{p_col}: {len(child) - len(missing)}/{len(child)} found"
              + (f", e.g. missing {sorted(missing)[:3]}" if missing else ""))

    with open(DATASET / "marketing_requests.csv", encoding="utf-8") as f:
        scored = {r["case_id"] for r in csv.DictReader(f)}
    with open(DATASET / "sample_marketing_requests.csv", encoding="utf-8") as f:
        samples = {r["case_id"] for r in csv.DictReader(f)}
    scoped = column_values("case_scopes.sqlite", table_of("case_scopes.sqlite"), "case_id")
    print(f"  scored requests with scopes: {len(scored & scoped)}/{len(scored)}")
    print(f"  sample requests with scopes: {len(samples & scoped)}/{len(samples)}")
    print(f"  scored/sample case_id overlap: {len(scored & samples)}")


def rows_where(db_name: str, column: str, values) -> list:
    values = sorted(v for v in values if v is not None)
    if not values:
        return []
    table = table_of(db_name)
    marks = ",".join("?" * len(values))
    with connect(DATASET / db_name) as con:
        return [dict(r) for r in con.execute(
            f'SELECT * FROM "{table}" WHERE "{column}" IN ({marks})', values)]


def dump(title: str, rows: list) -> None:
    print(f"\n--- {title} ({len(rows)})")
    for r in rows:
        print("  " + ", ".join(f"{k}={short(v)}" for k, v in r.items()))


def trace_case(case_id: str) -> None:
    """Follow request -> scopes -> deliveries -> ads -> reports -> tests -> limits."""
    request = None
    for name in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        with open(DATASET / name, encoding="utf-8") as f:
            request = next((r for r in csv.DictReader(f) if r["case_id"] == case_id), request)
    if request is None:
        raise SystemExit(f"{case_id} not found in request files")
    print(f"=== {case_id}")
    for k, v in request.items():
        print(f"  {k}: {v}")

    scopes = rows_where("case_scopes.sqlite", "case_id", [case_id])
    dump("case_scopes", scopes)
    deliveries = rows_where("delivery_report.sqlite", "scope_id", {s["scope_id"] for s in scopes})
    dump("delivery_report", deliveries)
    dump("ads", rows_where("ads.sqlite", "ad_id", {d["ad_id"] for d in deliveries}))
    ids = {d["delivery_id"] for d in deliveries}
    for db in ("outcome_reports.sqlite", "secondary_reports.sqlite",
               "video_segment_metrics.sqlite", "ab_tests.sqlite"):
        dump(db, rows_where(db, "delivery_id", ids))
    limits = rows_where("ad_limits.sqlite", "scope_id", {s["scope_id"] for s in scopes})
    dump("ad_limits", limits)


def nl_values_markdown() -> str:
    """Markdown listing every distinct free-text rule value with its row count, verbatim."""
    queries = [
        ("ad_limits.reason", "ad_limits.sqlite",
         "SELECT reason, COUNT(*) FROM ad_limits GROUP BY reason ORDER BY 2 DESC, 1"),
        ("outcome_reports.measurement_definition", "outcome_reports.sqlite",
         "SELECT stage || ' | ' || measurement_definition, COUNT(*) FROM outcome_reports"
         " WHERE measurement_definition IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1"),
    ]
    lines = ["# Natural-language values in the data (generated, verbatim)", "",
             "Generated by `python code/scripts/explore.py --nl-values`. Do not edit by hand.", ""]
    for title, db, sql in queries:
        with connect(DATASET / db) as con:
            rows = con.execute(sql).fetchall()
        lines += [f"## {title} ({len(rows)} distinct values)", "", "| rows | value |", "| ---: | --- |"]
        lines += [f"| {n} | {str(v).replace('|', '\\|')} |" for v, n in rows]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--joins", action="store_true", help="check join-key coverage")
    parser.add_argument("--case", help="trace every row reachable from one case_id")
    parser.add_argument("--nl-values", action="store_true",
                        help="write docs/natural_language_values.md")
    args = parser.parse_args()
    if args.case:
        trace_case(args.case)
        return
    if args.nl_values:
        out = DATASET.parent / "docs" / "natural_language_values.md"
        out.write_text(nl_values_markdown(), encoding="utf-8", newline="\n")
        print(f"wrote {out}")
        return
    describe_tables()
    if args.joins:
        check_joins()


if __name__ == "__main__":
    main()
