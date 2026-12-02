"""The text vertices are embedded from, and re-embedding when it changes."""
from __future__ import annotations

import sqlite3

from trailhead.services.indexing.graph import PropertyGraph
from trailhead.services.indexing.live_indexer import LiveIndexer
from trailhead.services.indexing.sqlite_store import (
    EMBEDDING_TEXT_VERSION, _vertex_text, embeddings_need_rebuild, persist_graph,
    persist_indexed_files)


def test_function_text_has_words_location_docstring_and_code_without_docstring():
    graph = PropertyGraph()
    v = graph.add_vertex(
        "function", name="getNormalBackup", path="/home/u/proj/pkg/backups/backup.py", line=3,
        docstring="Download a backup.\n\nLonger details that are left out.",
        source='def getNormalBackup(dp):\n    """Download a backup.\n\n    Longer."""\n    return dp.fetch()\n')
    text = _vertex_text(v)
    assert text.splitlines()[0] == "function getNormalBackup (get normal backup)"
    assert "in pkg/backups/backup.py" in text
    assert "Download a backup." in text and "Longer details" not in text
    assert "return dp.fetch()" in text and "Longer.\"\"\"" not in text
    assert "/home/u" not in text


def test_text_is_capped_and_externals_and_modules_are_short():
    graph = PropertyGraph()
    big = graph.add_vertex("function", name="f", path="/p/m.py", line=1,
                           source="def f():\n" + "    x = 1\n" * 500)
    assert len(_vertex_text(big)) <= 1000
    assert _vertex_text(graph.add_vertex("external", name="os")) == "external module os"
    module = graph.add_vertex("module", name="util", path="/p/util.py", docstring="Helpers.")
    assert _vertex_text(module) == "module util\nin p/util.py\nHelpers."


def _db_with_embeddings(tmp_path, version):
    root = tmp_path / "src"
    root.mkdir(parents=True)
    (root / "a.py").write_text("def a():\n    pass\n")
    db = tmp_path / "db.sqlite"
    graph = PropertyGraph()
    v = graph.add_vertex("function", name="a", path=str(root / "a.py"), line=1)
    persist_graph(graph, db)
    persist_indexed_files(root, db)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO vertex_embeddings VALUES (?, 'm', 't', 1, x'00000000')", (v.id,))
        if version is not None:
            conn.execute("INSERT INTO meta VALUES ('embedding_text_version', ?)", (version,))
    return root, db


def test_embeddings_need_rebuild(tmp_path):
    _, old = _db_with_embeddings(tmp_path / "old", None)
    _, current = _db_with_embeddings(tmp_path / "cur", EMBEDDING_TEXT_VERSION)
    assert embeddings_need_rebuild(old) is True
    assert embeddings_need_rebuild(current) is False
    assert embeddings_need_rebuild(tmp_path / "missing.sqlite") is False


def test_synchronize_rebuilds_embeddings_from_an_older_text(tmp_path, monkeypatch):
    root, db = _db_with_embeddings(tmp_path, "1")
    rebuilt = []
    monkeypatch.setattr(LiveIndexer, "rebuild_full_index", lambda self: rebuilt.append(True))
    LiveIndexer(root=root, db_path=db, model_name="m").synchronize()
    assert rebuilt == [True]

    rebuilt.clear()
    LiveIndexer(root=root, db_path=db, model_name=None).synchronize()  # no model: keep
    assert rebuilt == []


def test_only_the_real_docstring_is_removed_from_the_source():
    graph = PropertyGraph()
    source = ('    def fetch(conn):\n'
              '        "Fetch accounts."\n'
              '        return conn.execute(\n'
              '            """SELECT id, name FROM accounts"""\n'
              '        )\n')
    v = graph.add_vertex("function", name="fetch", path="/p/db.py", line=1,
                         docstring="Fetch accounts.", source=source)
    text = _vertex_text(v)
    assert "SELECT id, name FROM accounts" in text
    assert text.count("Fetch accounts.") == 1      # from the docstring line, not the code


def test_code_sharing_the_docstrings_line_is_kept():
    graph = PropertyGraph()
    source = ('def fetch(conn):\n'
              '    "Fetch accounts."; return conn.execute("SELECT id FROM accounts")\n')
    v = graph.add_vertex("function", name="fetch", path="/p/db.py", line=1,
                         docstring="Fetch accounts.", source=source)
    assert 'conn.execute("SELECT id FROM accounts")' in _vertex_text(v)
