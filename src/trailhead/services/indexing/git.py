"""Small helpers for running git, shared by review and churn."""
from __future__ import annotations

import codecs
import subprocess
from pathlib import Path


class GitError(RuntimeError):
    """git could not do what was asked (not a repository, unknown ref ...)."""


def run_git(root: Path, *args: str) -> str:
    """Run git in *root* and return its standard output."""
    try:
        # core.quotePath=false: non-ASCII names come through as UTF-8.
        done = subprocess.run(["git", "-C", str(root), "-c", "core.quotePath=false", *args],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="surrogateescape", check=False)
    except FileNotFoundError as exc:
        raise GitError("git is not installed") from exc
    if done.returncode != 0:
        raise GitError(done.stderr.strip() or f"git {' '.join(args)} failed")
    return done.stdout


def unquote_path(raw: str) -> str:
    """A path as git prints it, decoded.

    git quotes names containing a double quote, backslash, tab or newline
    C-style (``"quote\\"name.py"``), even with core.quotePath=false.
    """
    if len(raw) >= 2 and raw.startswith('"') and raw.endswith('"'):
        return codecs.escape_decode(raw[1:-1].encode("utf-8"))[0].decode("utf-8", "surrogateescape")
    return raw


def repository_root(path: Path) -> Path:
    """The top directory of the git repository containing *path*."""
    return Path(run_git(path, "rev-parse", "--show-toplevel").strip()).resolve()
