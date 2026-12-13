"""Write plans to output.csv atomically, with the template header and request-file order."""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Iterable

from agent.data import DEFAULT_DATASET
from agent.plan import COLUMNS, Plan

TEMPLATE = DEFAULT_DATASET / "output.csv"
REQUESTS = DEFAULT_DATASET / "marketing_requests.csv"


def template_header(template: Path = TEMPLATE) -> list[str]:
    """Read the required header from the blank submission template."""
    with open(template, encoding="utf-8", newline="") as f:
        return next(csv.reader(f))


def request_order(requests: Path = REQUESTS) -> list[str]:
    """case_id values in request-file order."""
    with open(requests, encoding="utf-8", newline="") as f:
        return [row["case_id"] for row in csv.DictReader(f)]


def ordered(plans: Iterable[Plan], order: list[str]) -> list[Plan]:
    """Sort plans into request order; fail on duplicates, gaps or unknown cases."""
    by_case: dict[str, Plan] = {}
    for plan in plans:
        if plan.case_id in by_case:
            raise ValueError(f"duplicate plan for {plan.case_id}")
        by_case[plan.case_id] = plan
    unknown = sorted(by_case.keys() - set(order))
    missing = [c for c in order if c not in by_case]
    if unknown or missing:
        raise ValueError(f"plans do not match requests: missing={missing[:5]} unknown={unknown[:5]}")
    return [by_case[c] for c in order]


def write_output(plans: Iterable[Plan], path: Path | str, requests: Path = REQUESTS,
                 template: Path = TEMPLATE, order: list[str] | None = None) -> Path:
    """Write UTF-8, LF-terminated output.csv via a temp file and os.replace.

    Rows follow `order` when given (e.g. a sample or partial run), else the request file.
    """
    path = Path(path)
    header = template_header(template)
    if tuple(header) != COLUMNS:
        raise ValueError(f"template header {header} differs from plan columns {list(COLUMNS)}")
    rows = [plan.to_row() for plan in ordered(plans, order if order is not None else request_order(requests))]
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
