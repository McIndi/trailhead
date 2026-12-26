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


class NoticesTable(unittest.TestCase):
    """Fake pyproject and notices; compares both ways."""

    def run_check(self, sbom, table):
        text = "## Direct dependencies\n\n| Name | Declared licence | Used under |\n| --- | --- | --- |\n"
        text += "\n".join(f"| {n} | MIT | |" for n in table) + "\n\n## Reviewed packages\n| x | y | z |\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "N.md"
            path.write_text(text, encoding="utf-8")
            with mock.patch.object(nt, "NOTICES", path), \
                 mock.patch.object(nt, "direct_dependencies", return_value=["a", "b-c"]):
                return nt.check(sbom)

    def test_matching_table_and_sbom_pass(self):
        self.assertEqual(self.run_check(bom("a", "b_c", "extra"), ["a", "b_c"]), [])

    def test_missing_row_fails(self):
        self.assertTrue(any("lack: b-c" in p for p in self.run_check(None, ["a"])))

    def test_extra_row_fails(self):
        out = self.run_check(None, ["a", "b-c", "ghost"])
        self.assertTrue(any("not a dependency: ghost" in p for p in out), out)

    def test_sbom_without_a_direct_dependency_fails(self):
        out = self.run_check(bom("a"), ["a", "b-c"])
        self.assertTrue(any("SBOM lacks a direct dependency: b-c" in p for p in out), out)


class RealPyproject(unittest.TestCase):
    def test_names_base_and_extras_but_not_dev(self):
        names = nt.direct_dependencies()
        for want in ("fastapi", "sentence-transformers", "tree-sitter-rust", "ruamel-yaml"):
            self.assertIn(want, names)
        self.assertNotIn("pytest", names)
        self.assertNotIn("httpx", names)

    def test_committed_notices_match_pyproject(self):
        self.assertEqual(nt.check(None), [])


class CommandLine(unittest.TestCase):
    def test_write_needs_an_sbom(self):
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
