"""Path conventions shared by the indexer and the queries."""
from __future__ import annotations

from pathlib import Path, PurePosixPath

TEST_DIRECTORIES = frozenset({"test", "tests", "testing", "testsuite"})


def is_test_path(path: str) -> bool:
    """True for files that look like tests (by directory or file name).

    Matches ``test_*``, ``*_test.*`` (Python, Go), ``conftest.py``,
    Django's ``tests.py`` and ``tests_*``,
    ``*.test.*`` and ``*.spec.*`` (JavaScript, TypeScript), ``*Test.*`` and
    ``*Tests.*`` (Java, Kotlin, C#, PHP), and any file under a ``test``,
    ``tests``, ``testing`` or ``testsuite`` directory.  The SQL filter in the
    templates (``_NOT_TEST_PATH``) follows the same rules.  Backslashes
    count as separators on every platform, as they do in the SQL filter.
    """
    p = PurePosixPath(path.replace("\\", "/"))
    if p.name.startswith(("test_", "tests_")) or p.stem.endswith("_test"):
        return True
    if p.name in ("conftest.py", "tests.py"):
        return True
    if ".test." in p.name or ".spec." in p.name:
        return True
    if p.suffix in (".java", ".kt", ".cs", ".php") and p.stem.endswith(("Test", "Tests")):
        return True
    return any(part in TEST_DIRECTORIES for part in p.parts[:-1])


_GO_TEST_PREFIXES = ("Test", "Benchmark", "Fuzz", "Example")


def is_test_function(name: str, path: str) -> bool:
    """True for a function that a test runner runs, judged by its language.

    In a test file (see :func:`is_test_path`): Python and Ruby tests start
    with ``test``; PHP's with ``test`` in any case; Go's with ``Test``,
    ``Benchmark``, ``Fuzz`` or ``Example``.  Java, Kotlin and C# mark tests
    with annotations, and JavaScript, TypeScript and the rest pass tests as
    anonymous callbacks, none of which the index records, so for those
    every function in a test file counts.
    """
    if not is_test_path(path):
        return False
    suffix = Path(path).suffix.lower()
    if suffix in (".py", ".rb"):
        return name.startswith("test")
    if suffix == ".php":
        return name.lower().startswith("test")
    if suffix == ".go":
        return name.startswith(_GO_TEST_PREFIXES)
    return True
