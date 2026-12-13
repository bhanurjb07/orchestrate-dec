"""Build ../code.zip from a clean submission-stage/ copy of code/.

    python scripts/package.py --run-dir runs/<final run id>

- Stages code/ into <repo>/submission-stage/, leaving out .env, .venv, cache/, runs/, __pycache__,
  *.pyc and editor or build files, so nothing outside code/ goes in.
- Copies the final run's traces/ into the stage as traces/ (the scored agent traces).
- Refuses to build when a staged file contains an API key: known key patterns, or the value of any
  *_API_KEY variable from the environment or code/.env (values are compared, never printed).
- Moves an earlier code.zip aside to code.zip.prev, writes a fresh one with the files at its root,
  and prints the file list.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent
STAGE = REPO / "submission-stage"
ZIP = REPO / "code.zip"
EXCLUDE_DIRS = {".venv", "venv", "cache", "runs", "__pycache__", ".pytest_cache", ".mypy_cache", ".idea",
                ".vscode", ".git", "node_modules", "build", "dist", "submission-stage"}
EXCLUDE_FILES = {".env", ".DS_Store", "Thumbs.db"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".zip", ".log", ".tmp"}
KEY_PATTERNS = [re.compile(p) for p in (r"sk-ant-[A-Za-z0-9_\-]{20,}", r"AIza[0-9A-Za-z_\-]{30,}",
                                        r"sk-[A-Za-z0-9]{32,}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----")]


def wanted(path: Path) -> bool:
    """True for a file under code/ that belongs in the submission."""
    rel = path.relative_to(CODE)
    if any(part in EXCLUDE_DIRS for part in rel.parts[:-1]):
        return False
    return path.name not in EXCLUDE_FILES and path.suffix not in EXCLUDE_SUFFIXES and \
        not (path.name.startswith(".env") and path.name != ".env.example")


def secret_values() -> list[str]:
    """Values of *_API_KEY settings from the environment and code/.env (only to search for them)."""
    values = [v for k, v in os.environ.items() if k.endswith("_API_KEY") and len(v) >= 8]
    env = CODE / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, value = line.partition("=")
            value = value.strip().strip('"').strip("'")
            if sep and key.strip().endswith("_API_KEY") and len(value) >= 8:
                values.append(value)
    return values


def leaks(stage: Path) -> list[str]:
    """Staged files that contain a key (file names only)."""
    values = secret_values()
    found = []
    for path in sorted(p for p in stage.rglob("*") if p.is_file()):
        text = path.read_bytes().decode("utf-8", errors="replace")
        if any(p.search(text) for p in KEY_PATTERNS) or any(v in text for v in values):
            found.append(str(path.relative_to(stage)))
    return found


def stage(run_dir: Path) -> list[Path]:
    """Fresh stage: code/ files plus the run's traces/."""
    if STAGE.exists():
        shutil.rmtree(STAGE)
    files = [p for p in sorted(CODE.rglob("*")) if p.is_file() and wanted(p)]
    for path in files:
        target = STAGE / path.relative_to(CODE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    traces = run_dir / "traces"
    if not traces.is_dir():
        raise SystemExit(f"no traces/ in {run_dir}")
    shutil.copytree(traces, STAGE / "traces")
    return sorted(p for p in STAGE.rglob("*") if p.is_file())


def build_zip(files: list[Path]) -> None:
    if ZIP.exists():
        ZIP.replace(ZIP.with_name("code.zip.prev"))
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(STAGE).as_posix())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="the final run's directory (its traces/ are included)")
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    run_dir = run_dir if run_dir.is_absolute() else CODE / run_dir
    files = stage(run_dir)
    found = leaks(STAGE)
    if found:
        print("refusing to build code.zip: a key was found in " + ", ".join(found))
        return 1
    for required in ("README.md", "main.py", "requirements.txt", ".env.example", "evaluation/evaluation.md",
                     "evaluation/usage_report.md"):
        if not (STAGE / required).is_file():
            print(f"warning: {required} is missing from the stage")
    build_zip(files)
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
    traces = sum(n.startswith("traces/") for n in names)
    for name in names:
        if not name.startswith("traces/"):
            print(name)
    print(f"traces/: {traces} files")
    print(f"wrote {ZIP} ({ZIP.stat().st_size / 1024:.0f} KB, {len(names)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
