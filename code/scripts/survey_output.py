"""Survey the JSON shape of sample_output.csv: keys per level, row counts, types, enum values.

Usage: python code/scripts/survey_output.py [path/to/sample_output.csv]
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "dataset" / "sample_output.csv"
ENUM_KEYS = {"status", "unit", "operator", "name", "meets_limit", "fits_budget", "fits_deadline"}


def type_name(value) -> str:
    """JSON type name of a value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "int" if isinstance(value, int) else "float"
    if isinstance(value, list):
        inner = sorted({type_name(v) for v in value})
        return f"list[{'|'.join(inner) or 'empty'}]"
    return "object" if isinstance(value, dict) else "string"


def walk(obj: dict, prefix: str, seen: dict, types: dict, enums: dict) -> None:
    """Record every dotted key path of one object."""
    for key, value in obj.items():
        path = f"{prefix}{key}"
        seen[path] += 1
        types[path][type_name(value)] += 1
        if key in ENUM_KEYS and not isinstance(value, (dict, list)):
            enums[path][json.dumps(value)] += 1
        if isinstance(value, dict):
            walk(value, path + ".", seen, types, enums)


def survey(path: Path) -> None:
    """Print the survey for every _json column and the scalar columns."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    print(f"{path.name}: {len(rows)} rows; header = {','.join(header)}\n")
    for column in [c for c in header if c.endswith("_json")]:
        entries = Counter()
        row_use: dict[str, set] = defaultdict(set)
        seen, types, enums = Counter(), defaultdict(Counter), defaultdict(Counter)
        empty = 0
        for row in rows:
            items = json.loads(row[column])
            empty += not items
            for item in items:
                entries["n"] += 1
                local = Counter()
                walk(item, "", local, types, enums)
                seen.update(local)
                for key in local:
                    row_use[key].add(row["case_id"])
        print(f"== {column}: {entries['n']} entries; empty [] in {empty}/{len(rows)} rows")
        for key in sorted(seen, key=lambda k: (-seen[k], k)):
            kinds = ", ".join(f"{t}:{n}" for t, n in types[key].most_common())
            print(f"  {key:<34} entries={seen[key]:<4} rows={len(row_use[key]):<3} types[{kinds}]")
        for key, values in sorted(enums.items()):
            print(f"  values {key}: " + ", ".join(f"{v}={n}" for v, n in values.most_common()))
        print()
    unalloc = Counter(type_name(json.loads(r["unallocated_budget_usd"])) for r in rows)
    print(f"== unallocated_budget_usd raw types: {dict(unalloc)}")
    print(f"== rationale: empty in {sum(1 for r in rows if not r['rationale'].strip())} rows;"
          f" max length {max(len(r['rationale']) for r in rows)} chars")


if __name__ == "__main__":
    survey(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
