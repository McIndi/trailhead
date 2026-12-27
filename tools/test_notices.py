"""Tests for tools/notices.py and tools/check_notices_open.py. Run:
python -m unittest discover -s tools -p "test_*.py"
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_notices_open as co  # noqa: E402
import notices as nt  # noqa: E402


def bom(*pairs):
    return {"components": [{"name": n, "version": v} for n, v in pairs]}


def bom(*names):
    return {"components": [{"name": n, "version": "1"} for n in names]}


TABLE_HEAD = "## Dependencies\n\n| Name | Kind | Declared licence | Used under |\n| --- | --- | --- | --- |\n"


class NoticesTable(unittest.TestCase):
    """Fake pyproject and notices."""

    def run_check(self, sboms, rows):
        text = TABLE_HEAD + "\n".join(f"| {n} | {k} | MIT | |" for n, k in rows)
        text += "\n\n## Licence texts\n| x | y | z | w |\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "N.md"
            path.write_text(text, encoding="utf-8")
            with mock.patch.object(nt, "NOTICES", path), \
                 mock.patch.object(nt, "direct_dependencies", return_value=["a", "b-c"]):
                return nt.check(sboms)

    ROWS = [("a", "Direct"), ("b_c", "Direct"), ("dep", "Transitive")]

    def test_matching_table_and_sbom_pass(self):
        self.assertEqual(self.run_check([bom("a", "b_c", "dep")], self.ROWS), [])

    def test_missing_direct_row_fails(self):
        out = self.run_check(None, [("a", "Direct")])
        self.assertTrue(any("lack a direct dependency: b-c" in p for p in out), out)

    def test_removed_direct_dependency_fails(self):
        out = self.run_check(None, self.ROWS + [("ghost", "Direct")])
        self.assertTrue(any("not in pyproject.toml: ghost" in p for p in out), out)

    def test_transitive_package_without_a_notice_fails(self):
        out = self.run_check([bom("a", "b_c", "dep", "new-transitive")], self.ROWS)
        self.assertTrue(any("without a notice: new-transitive" in p for p in out), out)

    def test_other_platform_row_is_allowed(self):
        self.assertEqual(self.run_check([bom("a", "b_c")], self.ROWS), [])

    def test_sbom_without_a_direct_dependency_fails(self):
        out = self.run_check([bom("a", "dep")], self.ROWS)
        self.assertTrue(any("SBOM lacks a direct dependency: b-c" in p for p in out), out)


class Render(unittest.TestCase):
    def test_texts_grouped_and_missing_text_is_open(self):
        boms = [{"components": [
            {"name": "a", "licenses": [{"license": {"id": "MIT"}}]},
            {"name": "dep1", "licenses": [{"license": {"id": "MIT"}}]},
            {"name": "dep2", "licenses": [{"license": {"id": "MIT"}}]},
            {"name": "nolic", "licenses": [{"license": {"id": "MIT"}}]}]}]
        f = {"path": "licenses/LICENSE", "text": "MIT text\n"}
        texts = [{"a": {"files": [f]}, "dep1": {"files": [f]}, "dep2": {"files": [f]},
                  "nolic": {"files": []}}]
        with mock.patch.object(nt, "direct_dependencies", return_value=["a"]):
            out = nt.render(boms, texts)
        self.assertEqual(out.count("MIT text"), 1)
        self.assertIn("Shipped by: a (licenses/LICENSE); dep1 (licenses/LICENSE); dep2 (licenses/LICENSE)", out)
        self.assertIn("* OPEN: nolic: no licence file", out)
        self.assertIn("| dep1 | Transitive | MIT |", out)


class RealPyproject(unittest.TestCase):
    def test_names_base_and_extras_but_not_dev(self):
        names = nt.direct_dependencies()
        for want in ("fastapi", "sentence-transformers", "tree-sitter-rust", "ruamel-yaml"):
            self.assertIn(want, names)
        self.assertNotIn("pytest", names)
        self.assertNotIn("httpx", names)

    def test_committed_notices_match_pyproject(self):
        self.assertEqual(nt.check(None), [])

    def test_committed_notices_have_the_scope_statement_and_the_rulings(self):
        text = nt.NOTICES.read_text(encoding="utf-8")
        self.assertIn("does not cover the default Linux", text)
        self.assertIn("NVIDIA", text)
        self.assertIn("Linux x86-64 with Python 3.14", text)
        self.assertIn("BSL-1.0", text)
        self.assertIn("Apache-2.0 WITH LLVM-exception", text)
        self.assertIn("torch==2.16.0+cpu", text)
        self.assertIn("a `torch/lib` inventory is needed", text)
        # One OPEN line holds the publish boundary until Level 2 is done.
        items = co.open_items(text)
        self.assertEqual(len(items), 1, items)
        self.assertIn("Level 2 before any release or PyPI upload", items[0][1])
        self.assertNotIn("torch 2.16", items[0][1])


class CommandLine(unittest.TestCase):
    def test_write_needs_an_sbom_and_texts(self):
        with self.assertRaises(SystemExit) as cm:
            nt.main(["--write"])
        self.assertEqual(cm.exception.code, 2)

    def test_one_mode_only(self):
        with self.assertRaises(SystemExit) as cm:
            nt.main([])
        self.assertEqual(cm.exception.code, 2)


class OpenItems(unittest.TestCase):
    def test_open_line_found(self):
        text = "fine\n* OPEN: numpy libquadmath: GCC version\n"
        self.assertEqual(co.open_items(text), [(2, "* OPEN: numpy libquadmath: GCC version")])

    def test_clean_text(self):
        self.assertEqual(co.open_items("all proven\nopened door\n"), [])

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.md"
            bad.write_text("OPEN: x: y\n", encoding="utf-8")
            good = Path(tmp) / "good.md"
            good.write_text("nothing open\n", encoding="utf-8")
            self.assertEqual(co.main([str(bad)]), 1)
            self.assertEqual(co.main([str(good)]), 0)


if __name__ == "__main__":
    unittest.main()
