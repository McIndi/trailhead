"""Import change history (churn) from git into the trailhead database.

Complex code that changes often is where defects concentrate.  This reads
``git log --numstat`` once and stores, per file, how many commits touched
it, the lines added and deleted, how many authors, and when it last
changed.  The ``file_hotspots`` and ``function_hotspots`` templates join it
with complexity (and coverage, when imported).

Churn is per file: per-function history (``git log -L``) is far too slow
on a real repository.
"""
from __future__ import annotations

import datetime
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from trailhead.services.indexing.git import GitError, repository_root, run_git, unquote_path
from trailhead.services.indexing.sqlite_store import SCHEMA_SQL, _run_migrations

META_SINCE = "churn_since"
META_IMPORTED_AT = "churn_imported_at"
_RECORD = "\x1e"
_FIELD = "\x1f"


@dataclass
class FileChurn:
    commits: int = 0
    added: int = 0
    deleted: int = 0
    last_commit_at: int = 0

    def __post_init__(self) -> None:
        self.authors: set[str] = set()


@dataclass
class ChurnImport:
    commits: int
    files: int
    matched_files: int
    skipped_commits: int = 0


def read_churn(root: Path, since: str | None, *,
               max_files: int | None = 100) -> tuple[int, int, dict[str, FileChurn]]:
    """``(commits counted, commits skipped, {absolute path: churn})`` from git.

    Merge commits are skipped and renames are not followed, so a renamed
    file's history starts at the rename.  Commits touching more than
    *max_files* files (a license header or formatter sweep) are skipped,
    since they would make every file look equally changed.
    """
    args = ["log", "--no-merges", "--no-renames", "--numstat",
            f"--format={_RECORD}%H{_FIELD}%ae{_FIELD}%at"]
    if since:
        args.append(f"--since={since}")
    files: dict[str, FileChurn] = {}
    commits = skipped = 0
    for record in run_git(root, *args).split(_RECORD):
        lines = record.strip("\n").splitlines()
        if not lines:
            continue
        header = lines[0].split(_FIELD)
        if len(header) != 3:
            continue
        changes = [parts for parts in (line.split("\t") for line in lines[1:]) if len(parts) == 3]
        if max_files is not None and len(changes) > max_files:
            skipped += 1
            continue
        commits += 1
        _, author, timestamp = header
        for added, deleted, name in changes:
            churn = files.setdefault(str((root / unquote_path(name)).resolve()), FileChurn())
            churn.commits += 1
            churn.added += int(added) if added.isdigit() else 0      # "-" for binary files
            churn.deleted += int(deleted) if deleted.isdigit() else 0
            churn.authors.add(author)
            churn.last_commit_at = max(churn.last_commit_at, int(timestamp))
    return commits, skipped, files


def import_churn(db_path: Path, root: Path, *, since: str | None = "12 months ago",
                 max_files: int | None = 100) -> ChurnImport:
    """Replace the stored churn with the history of the repository at *root*."""
    root = repository_root(root)
    commits, skipped, files = read_churn(root, since, max_files=max_files)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _run_migrations(conn)
        indexed = {row[0] for row in conn.execute(
            "SELECT DISTINCT path FROM vertices WHERE label = 'module'")}
        conn.execute("DELETE FROM file_churn")
        conn.executemany(
            "INSERT INTO file_churn(path, commits, added, deleted, authors, last_commit_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(path, c.commits, c.added, c.deleted, len(c.authors), c.last_commit_at)
             for path, c in files.items()],
        )
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        conn.executemany("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                         [(META_SINCE, since or "all history"), (META_IMPORTED_AT, now)])
    return ChurnImport(commits=commits, files=len(files),
                       matched_files=sum(1 for p in files if p in indexed),
                       skipped_commits=skipped)


__all__ = ["ChurnImport", "FileChurn", "GitError", "import_churn", "read_churn"]
