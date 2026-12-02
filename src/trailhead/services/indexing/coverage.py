"""Import measured test coverage into the trailhead database.

Coverage is stored per line (``line_coverage``: path, line, hits, plus
``coverage_files`` for every file the report mentions) rather than per vertex, so it survives re-indexing: vertex ids change on every full
build, file paths and line numbers do not.  The ``function_coverage`` view
joins it to function and class vertices by line range.

Supported report formats (detected from the content):

* coverage.py JSON (``coverage json``)
* LCOV (``lcov.info``: JavaScript/TypeScript, Rust, C/C++, Go via converters)
* Cobertura XML (``coverage xml``, Jest, .NET coverlet, gocover-cobertura ...)
"""
from __future__ import annotations

import datetime
import json
import sqlite3
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from trailhead.services.indexing.sqlite_store import SCHEMA_SQL, _run_migrations

META_REPORT = "coverage_report"
META_FORMAT = "coverage_format"
META_IMPORTED_AT = "coverage_imported_at"


class CoverageMismatch(ValueError):
    """No file in the report is in the index; nothing was stored."""

    def __init__(self, message: str, unmatched: list[str]):
        super().__init__(message)
        self.unmatched = unmatched


@dataclass
class CoverageImport:
    """What an import found and stored."""

    format: str
    files_in_report: int
    lines: int
    matched_files: int
    unmatched_files: list[str] = field(default_factory=list)


def detect_format(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith("{"):
        return "coverage.py-json"
    if stripped.startswith("<"):
        return "cobertura-xml"
    if "SF:" in text and ("DA:" in text or "end_of_record" in text):
        return "lcov"
    raise ValueError(
        "Unrecognized coverage report: expected coverage.py JSON, LCOV or Cobertura XML"
    )


def _resolve(name: str, bases: list[Path]) -> str:
    path = Path(name)
    if path.is_absolute():
        return str(path.resolve())
    candidates = [(base / path).resolve() for base in bases]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def parse_report(text: str, root: Path) -> tuple[str, dict[str, dict[int, int]]]:
    """Return ``(format, {absolute path: {line: hits}})`` for a coverage report.

    Relative paths in the report are resolved against *root* (for Cobertura,
    against each ``<source>`` first).
    """
    fmt = detect_format(text)
    lines: dict[str, dict[int, int]] = {}

    if fmt == "coverage.py-json":
        data = json.loads(text)
        files = data.get("files")
        if not isinstance(files, dict):
            raise ValueError("coverage.py JSON report has no 'files' object")
        for name, info in files.items():
            per_line = lines.setdefault(_resolve(name, [root]), {})
            for n in info.get("missing_lines", []):
                per_line.setdefault(int(n), 0)
            for n in info.get("executed_lines", []):
                per_line[int(n)] = 1

    elif fmt == "lcov":
        current: dict[int, int] | None = None
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("SF:"):
                current = lines.setdefault(_resolve(line[3:], [root]), {})
            elif line.startswith("DA:") and current is not None:
                parts = line[3:].split(",")
                if len(parts) >= 2:
                    number, hits = int(parts[0]), int(float(parts[1]))
                    current[number] = current.get(number, 0) + hits
            elif line == "end_of_record":
                current = None

    else:
        tree = ET.fromstring(text)
        bases = [Path(s.text.strip()) for s in tree.iter("source") if s.text and s.text.strip()]
        bases = [b if b.is_absolute() else root / b for b in bases] + [root]
        for cls in tree.iter("class"):
            filename = cls.get("filename")
            if not filename:
                continue
            per_line = lines.setdefault(_resolve(filename, bases), {})
            for entry in cls.iter("line"):
                number, hits = entry.get("number"), entry.get("hits")
                if number is None or hits is None:
                    continue
                per_line[int(number)] = per_line.get(int(number), 0) + int(float(hits))

    return fmt, lines


def import_coverage(db_path: Path, report: Path, *, root: Path | None = None) -> CoverageImport:
    """Replace the stored coverage with the contents of *report*.

    *root* is the directory the coverage run used for relative paths; it
    defaults to the directory that holds the report.
    """
    report = report.resolve()
    root = (root or report.parent).resolve()
    fmt, per_file = parse_report(report.read_text(encoding="utf-8"), root)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)
        indexed = {row[0] for row in conn.execute(
            "SELECT DISTINCT path FROM vertices WHERE label = 'module'")}
        unmatched = sorted(p for p in per_file if p not in indexed)
        if per_file and len(unmatched) == len(per_file):
            # Almost always a wrong root: keep the coverage already stored.
            raise CoverageMismatch(
                f"none of the {len(per_file)} files in the report are in the index "
                f"(first one: {unmatched[0]}); pass the directory the tests ran in "
                "as the root for relative paths",
                unmatched,
            )
        conn.execute("DELETE FROM line_coverage")
        conn.execute("DELETE FROM coverage_files")
        conn.executemany("INSERT INTO coverage_files(path) VALUES (?)",
                         [(path,) for path in per_file])
        conn.executemany(
            "INSERT INTO line_coverage(path, line, hits) VALUES (?, ?, ?)",
            [(path, number, hits)
             for path, entries in per_file.items()
             for number, hits in entries.items()],
        )
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        conn.executemany(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            [(META_REPORT, str(report)), (META_FORMAT, fmt), (META_IMPORTED_AT, now)],
        )

    return CoverageImport(
        format=fmt,
        files_in_report=len(per_file),
        lines=sum(len(v) for v in per_file.values()),
        matched_files=len(per_file) - len(unmatched),
        unmatched_files=unmatched,
    )
