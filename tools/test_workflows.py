"""Level 1 guards on the workflow files. Run:
python -m unittest discover -s tools -p "test_*.py"
"""
import re
import unittest
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


class Workflows(unittest.TestCase):
    def test_every_action_is_pinned_to_a_full_sha(self):
        for path in WORKFLOWS.glob("*.yml"):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                m = re.match(r"\s*(?:-\s*)?uses:\s*(\S+)", line)
                if m and not m.group(1).startswith("./"):
                    self.assertRegex(m.group(1), r"@[0-9a-f]{40}$", f"{path.name}:{n}")

    def test_release_runs_the_open_gate_before_the_upload(self):
        text = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
        self.assertIn("check_notices_open.py", text)
        self.assertLess(text.index("check_notices_open.py"), text.index("upload_release_assets.sh"))
        self.assertNotRegex(text, r"if:\s*false")

    def test_pypi_publish_sits_behind_the_open_gate(self):
        text = (WORKFLOWS / "publish.yml").read_text(encoding="utf-8")
        self.assertIn("check_notices_open.py", text)
        self.assertNotRegex(text, r"if:\s*false")
        # test needs the gate; build needs test; each publish job needs a job before it.
        self.assertRegex(text, r"test:\s*\n\s+name: Run tests\s*\n\s+needs: notices-gate")
        self.assertRegex(text, r"build:[\s\S]*?needs: test")
        self.assertRegex(text, r"publish-testpypi:[\s\S]*?needs: build")
        self.assertRegex(text, r"publish-pypi:[\s\S]*?needs: publish-testpypi")


if __name__ == "__main__":
    unittest.main()
