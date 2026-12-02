"""Path conventions shared by the indexer and the queries."""
from __future__ import annotations

from pathlib import Path

TEST_DIRECTORIES = frozenset({"test", "tests", "testing", "testsuite"})


def is_test_path(path: str) -> bool:
    """True for files that look like tests (by directory or file name).

    Matches ``test_*.py``, ``*_test.py``, ``conftest.py`` and any file under
    a ``test``, ``tests``, ``testing`` or ``testsuite`` directory.  The SQL
    filter in the coverage and structure templates follows the same rules.
    """
    p = Path(path)
    if p.name.startswith("test_") or p.stem.endswith("_test") or p.name == "conftest.py":
        return True
    return any(part in TEST_DIRECTORIES for part in p.parts[:-1])
