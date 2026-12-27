"""Level 1 guards on the workflow files. Run:
python -m unittest discover -s tools -p "test_*.py"
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


class PublishBoundary(unittest.TestCase):
    def test_the_gate_script_blocks_on_the_committed_notices(self):
        import check_notices_open as co
        self.assertEqual(co.main([str(Path(__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md")]), 1)


class TorchInstall(unittest.TestCase):
    TOOLS = Path(__file__).resolve().parent

    def test_torch_is_pinned_by_hash_with_the_local_version(self):
        text = (self.TOOLS / "requirements-torch.txt").read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^torch==2\.16\.0\+cpu \\")
        self.assertRegex(text, r"--hash=sha256:[0-9a-f]{64}")
        for line in text.splitlines():
            if line.strip() and not line.startswith(("#", " ", "torch==")):
                self.fail(f"only torch belongs in this file: {line}")

    def test_constraint_cannot_be_met_from_pypi(self):
        text = (self.TOOLS / "constraints-torch.txt").read_text(encoding="utf-8")
        self.assertIn("torch==2.16.0+cpu", text)

    def test_install_uses_the_index_only_for_torch(self):
        text = (self.TOOLS / "install_runtime.sh").read_text(encoding="utf-8")
        self.assertIn("--require-hashes", text)
        self.assertIn("--no-deps", text)
        self.assertIn("--index-url https://download.pytorch.org/whl/cpu", text)
        self.assertNotIn("extra-index-url", text)
        self.assertNotIn("--index-url", text.split("-c tools/constraints-torch.txt")[1])
        self.assertIn("-c tools/constraints-torch.txt", text)

    def test_ci_and_the_sbom_build_use_it(self):
        self.assertIn("install_runtime.sh", (WORKFLOWS / "licences.yml").read_text(encoding="utf-8"))
        self.assertIn("install_runtime.sh", (self.TOOLS / "build_sbom.sh").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
