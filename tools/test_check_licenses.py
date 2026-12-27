"""Tests for tools/check_licenses.py. Run: python -m unittest tools.test_check_licenses

Uses fake package metadata only. Nothing is installed or downloaded.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_licenses as cl  # noqa: E402


class _Meta(dict):
    def get_all(self, key):
        return self.get(key + "_all")


class _Dist:
    def __init__(self, name, version, files=(), **fields):
        self.version = version
        self.files = list(files)
        self.metadata = _Meta(Name=name, **fields)


def problems(name, version, notices="", files=(), **fields):
    return cl.check_distributions([_Dist(name, version, files, **fields)], notices)


class AllowList(unittest.TestCase):
    def test_permissive_passes(self):
        for lic in ("MIT", "BSD-3-Clause", "Apache-2.0", "ISC", "ZPL-2.1", "BSD-3-Clause AND TCL", "Apache 2.0 License", "BlueOak-1.0.0", "OLDAP-2.8",
                    "Apache-2.0 OR BSD-3-Clause", "MIT AND (ISC OR Zlib)"):
            self.assertEqual(problems("ok", "1", **{"License-Expression": lic}), [], lic)

    def test_bsl_and_the_llvm_pair_pass(self):
        self.assertEqual(problems("a", "1", **{"License-Expression": "BSL-1.0"}), [])
        torch = ("Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause "
                 "AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib")
        self.assertEqual(problems("a", "1", **{"License-Expression": torch}), [])
        self.assertEqual(problems("a", "1", **{"License-Expression": "Apache-2.0 WITH LLVM-exception"}), [])

    def test_unknown_with_pairs_fail(self):
        for lic in ("Apache-2.0 WITH Classpath-exception-2.0", "MIT WITH LLVM-exception",
                    "GPL-3.0-or-later WITH GCC-exception-3.1",
                    "Apache-2.0 AND MIT WITH Bison-exception-2.2",
                    "Apache-2.0 WITH LLVM-exception-2"):
            self.assertTrue(problems("a", "1", **{"License-Expression": lic}), lic)

    def test_and_needs_every_term_alone(self):
        self.assertTrue(problems("a", "1", **{"License-Expression": "MIT AND LGPL-3.0-only"}))
        self.assertTrue(problems("a", "1", **{"License-Expression":
            "Apache-2.0 WITH LLVM-exception AND GPL-3.0-only"}))

    def test_torch_cpu_has_its_own_entry_by_exact_version(self):
        self.assertIn(("torch", "2.16.0+cpu"), cl.REVIEWED_PACKAGES)
        self.assertNotIn(("torch", "2.16.0"), cl.REVIEWED_PACKAGES)
        why = cl.REVIEWED_PACKAGES[("torch", "2.16.0+cpu")]
        for word in ("download.pytorch.org/whl/cpu", "hash", "no PyPI"):
            self.assertIn(word, why)

    def test_blocked_fail(self):
        for lic in ("GPL-3.0-only", "AGPL-3.0-or-later", "SSPL-1.0", "EUPL-1.2",
                    "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-ND-4.0",
                    "LicenseRef-commercial", "MIT AND GPL-2.0-only"):
            self.assertTrue(problems("bad", "1", **{"License-Expression": lic}), lic)

    def test_lgpl_and_mpl_need_review(self):
        for lic in ("LGPL-3.0-only", "LGPL-2.1-or-later", "MPL-2.0"):
            self.assertTrue(problems("x", "1", **{"License-Expression": lic}), lic)

    def test_bundled_lgpl_package_has_exact_version_entry(self):
        fields = {"License-Expression": "BSD-3-Clause"}
        notices = "### scipy\n"
        rec = ["scipy.libs/libquadmath.so"]
        for name, ver in cl.REVIEWED_PACKAGES:
            if "LGPL" in cl.REVIEWED_PACKAGES[(name, ver)]:
                self.assertNotIn((name, "0.0.1"), cl.REVIEWED_PACKAGES)
        self.assertEqual(problems("scipy", "1", notices, rec, **fields), [])

    def test_every_reviewed_entry_has_a_reason(self):
        for key, why in cl.REVIEWED_PACKAGES.items():
            self.assertEqual(len(key), 2)
            self.assertTrue(why.strip(), key)

    def test_no_metadata_fails(self):
        self.assertTrue(problems("nolic", "1"))
        self.assertTrue(problems("nolic", "1", License="UNKNOWN"))

    def test_review_is_by_exact_version(self):
        fields = {"License-Expression": "LGPL-3.0-only"}
        cl.REVIEWED_PACKAGES[("fake-lgpl", "1.0")] = "test"
        try:
            self.assertEqual(problems("fake-lgpl", "1.0", **fields), [])
            self.assertTrue(problems("fake-lgpl", "1.1", **fields))
        finally:
            del cl.REVIEWED_PACKAGES[("fake-lgpl", "1.0")]

    def test_dual_licence_with_disallowed_side_needs_review(self):
        fields = {"License-Expression": "MIT OR GPL-3.0-or-later"}
        self.assertTrue(problems("dual", "1.0", **fields))
        cl.REVIEWED_PACKAGES[("dual", "1.0")] = "used under MIT"
        try:
            self.assertEqual(problems("dual", "1.0", **fields), [])
            self.assertTrue(problems("dual", "1.1", **fields))
        finally:
            del cl.REVIEWED_PACKAGES[("dual", "1.0")]
        self.assertTrue(problems("dual2", "1", **{"License-Expression": "GPL-3.0-only OR LicenseRef-x"}))


class BundledLibraries(unittest.TestCase):
    FIELDS = {"License-Expression": "BSD-3-Clause"}
    RECORD = ["fake/__init__.py", "fake.libs/libfoo-1a2b.so.1", "fake-1.0.dist-info/METADATA"]

    def test_libs_folder_needs_notices_section(self):
        self.assertTrue(problems("fake", "1.0", files=self.RECORD, **self.FIELDS))
        self.assertTrue(problems("fake", "1.0", notices="mentions fake in prose",
                                 files=self.RECORD, **self.FIELDS))

    def test_named_section_passes(self):
        self.assertEqual(problems("fake", "1.0", notices="### fake\n\n* libfoo: MIT\n",
                                  files=self.RECORD, **self.FIELDS), [])

    def test_dylibs_and_windows_paths(self):
        rec = ["fake\\x.py", "fake.dylibs\\libbar.dylib"]
        self.assertTrue(problems("fake", "1.0", files=rec, **self.FIELDS))

    def test_nested_libs_and_dylibs_folders(self):
        for rec in (["fake/.dylibs/libbar.dylib"], ["fake/sub/fake.libs/libbar.so"],
                    ["fake\\.dylibs\\libbar.dylib"]):
            self.assertTrue(problems("fake", "1.0", files=rec, **self.FIELDS), rec)
        self.assertEqual(problems("fake", "1.0", notices="### fake\n",
                                  files=["fake/.dylibs/libbar.dylib"], **self.FIELDS), [])

    def test_file_named_like_libs_is_not_a_folder(self):
        self.assertEqual(problems("plain", "1.0", files=["plain/data.libs"], **self.FIELDS), [])

    def test_no_libs_folder_needs_nothing(self):
        self.assertEqual(problems("plain", "1.0", files=["plain/a.py"], **self.FIELDS), [])

    def test_static_bundle_listed_by_name(self):
        self.assertTrue(problems("cryptography", "1", **self.FIELDS))
        self.assertEqual(problems("cryptography", "1", notices="### cryptography\n", **self.FIELDS), [])


if __name__ == "__main__":
    unittest.main()
