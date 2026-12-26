"""Write or check THIRD_PARTY_NOTICES.md.

    python tools/notices.py --write <python sbom>
    python tools/notices.py --check [sbom/dist/trailhead-python.cdx.json]

Trailhead is a library on PyPI. Its wheel holds only Trailhead code, so the
dependencies are installed by pip and are not pinned here. The package table
lists the direct dependencies named in pyproject.toml (the base list and every
extra) with the licence the Python SBOM records for each. The check passes
only when the table names exactly those packages and, given an SBOM, the SBOM
holds each of them. It does not need the SBOM tools: pass an SBOM file to
compare it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_licenses  # noqa: E402

NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"
PYPROJECT = ROOT / "pyproject.toml"

# Dual licences: the licence we use the package under. Empty today.
USED_UNDER: dict[str, str] = {}

HEADER = """# Third-party notices

## Product licence

Trailhead is licensed under the MIT License. See `LICENSE`.

## What ships

The Trailhead wheel and source archive hold Trailhead code and one HTML
template. They bundle no third-party code, fonts or scripts. The template
loads nothing from another site.

The packages below are installed by pip next to Trailhead. They are not
copied into it. Their versions are not pinned, so each release carries a
software bill of materials, `trailhead-python.cdx.json` (CycloneDX 1.6 JSON),
built from a clean install of `trailhead[all-languages]`. It lists every
package that install pulled in, direct and indirect, with versions. Build and
check instructions are in `sbom/README.md`.

This file is checked against `pyproject.toml` by `python tools/notices.py --check`.
Do not edit the table by hand: run `python tools/notices.py --write <python sbom>`.

## Licence terms that need attention

* MPL-2.0: `pathspec` and `tqdm` (`tqdm` is MPL-2.0 AND MIT). Both stay
  separate, unmodified pip packages. Sources: https://github.com/cpburnett/python-pathspec
  and https://github.com/tqdm/tqdm. Changes to MPL files, if ever made, must
  be published.
* Apache-2.0 components are not modified. Their NOTICE files, where they
  have one, stay in the installed packages.

## Bundled shared libraries

These wheels carry other projects' libraries. `tools/check_licenses.py` fails
if a wheel with a `*.libs` or `*.dylibs` folder has no section here. Names
and file hashes differ per platform. The lists cover the Linux x86-64 wheel
and the Windows wheel, read from the files in each wheel at the versions
named in the Reviewed packages list. Licence texts are in `sbom/licenses` and
ship with each release next to this file.

### numpy

* `libscipy_openblas64_` (OpenBLAS and LAPACK): BSD-3-Clause and BSD-3-Clause-Open-MPI.
* `msvcp140` (Windows): Microsoft Visual C++ Redistributable, Microsoft
  Software License Terms. Shipped only as the unmodified file inside the wheel.
  * OPEN: msvcp140 (numpy, scikit-learn Windows wheels): notice issue only, the licence is allowed by policy. The text of the Microsoft Software License Terms is not yet in this repository.

### scipy

* `libscipy_openblas` (OpenBLAS and LAPACK): BSD-3-Clause and BSD-3-Clause-Open-MPI.
* `libgfortran` (Linux): GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1.
  Texts: `licenses/gpl-3.0.txt` and `licenses/gcc-runtime-exception-3.1.txt`.
* `libquadmath` (Linux): LGPL-2.1-or-later. A separate shared library in
  `scipy.libs`, unmodified, so a user can replace it. Text:
  `licenses/lgpl-2.1.txt`. Source tree, not a version: https://gcc.gnu.org/git/?p=gcc.git;a=tree;f=libquadmath
  * OPEN: scipy libgfortran and libquadmath: the exact GCC version they were built from, and the source URL for that version.
  * OPEN: scipy libquadmath: how source is delivered (LGPL offer or link) for release builds.

### scikit-learn

* `libgomp` (Linux): GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1.
  Texts: `licenses/gpl-3.0.txt` and `licenses/gcc-runtime-exception-3.1.txt`.
* `msvcp140` (Windows): Microsoft Visual C++ Redistributable, Microsoft
  Software License Terms. Shipped only as the unmodified file inside the wheel.
* `vcomp140` (Windows): Microsoft Visual C++ OpenMP runtime, same terms.
  * OPEN: scikit-learn vcomp140: policy names msvcp140 only; whether vcomp140 falls under the same redistribution terms.

### torch

* The wheel keeps its own libraries in `torch/lib`, not in a `*.libs` folder,
  so the checker does not see them. The package metadata declares the
  combined licences of everything it includes (Apache-2.0, BSD-2-Clause,
  BSD-3-Clause, BSL-1.0, ISC, MIT, Zlib).
  * OPEN: torch: the files in `torch/lib` per platform and the licence of each (for example the OpenMP runtime) have not been listed.

## Open items

Lines marked OPEN (the word, then a colon, at the start of the item) name a component and the fact that is still
missing. They are allowed in this source repository. `tools/check_notices_open.py`
fails a closed-build release while any remain. Trailhead has no closed build.
"""


def _lic(comp: dict) -> str:
    out = []
    for entry in comp.get("licenses", []):
        e = entry.get("expression")
        lic = entry.get("license", {})
        out.append(e or lic.get("id") or (lic.get("name") or "unknown").split(" :: ")[-1])
    return "; ".join(out) or "unknown"


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


_NAME = re.compile(r"\s*([A-Za-z0-9_.\-]+)")


def direct_dependencies() -> list[str]:
    """Normalised names of the base dependencies and every extra in pyproject.toml."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    specs = list(project.get("dependencies", []))
    for extra, items in project.get("optional-dependencies", {}).items():
        if extra != "dev":  # test tools are not shipped
            specs += items
    names = set()
    for spec in specs:
        m = _NAME.match(spec)
        if m:
            names.add(_norm(m.group(1)))
    return sorted(names)


def _rows(bom: dict) -> list[tuple[str, str, str]]:
    """Table rows: name, declared licence, used under. Every direct
    dependency must be in the SBOM, which supplies the licence."""
    found = {_norm(c["name"]): (c["name"], _lic(c)) for c in bom["components"]}
    rows = []
    for name in direct_dependencies():
        if name not in found:
            raise SystemExit(f"{name} is in pyproject.toml but not in the SBOM.")
        rows.append((found[name][0], found[name][1], USED_UNDER.get(name, "")))
    return sorted(rows, key=lambda r: r[0].lower())


def render(bom: dict) -> str:
    out = [HEADER, "## Direct dependencies\n",
           "| Name | Declared licence | Used under |",
           "| --- | --- | --- |"]
    for name, lic, used in _rows(bom):
        out.append(f"| {name} | {lic} | {used} |")
    out += ["", "## Reviewed packages", "",
            "Each entry is in `REVIEWED_PACKAGES` in `tools/check_licenses.py`, "
            "by exact version. A new version needs a new entry.", ""]
    for (name, ver), why in sorted(check_licenses.REVIEWED_PACKAGES.items()):
        out.append(f"* `{name} {ver}`: {why}")
    return "\n".join(out) + "\n"


def table_names(text: str) -> set[str]:
    found = set()
    in_table = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_table = line.strip() == "## Direct dependencies"
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if in_table and line.startswith("|") and len(cells) == 3 \
                and cells[0] not in ("Name", "---"):
            found.add(_norm(cells[0]))
    return found


def check(bom: dict | None) -> list[str]:
    """The notices table must equal the direct dependencies, both ways. Given
    an SBOM, it must also hold every direct dependency."""
    if not NOTICES.exists():
        return ["THIRD_PARTY_NOTICES.md is missing"]
    have = table_names(NOTICES.read_text(encoding="utf-8"))
    want = set(direct_dependencies())
    problems = [f"notices lack: {n}" for n in sorted(want - have)]
    problems += [f"notices list something that is not a dependency: {n}" for n in sorted(have - want)]
    if bom is not None:
        actual = {_norm(c["name"]) for c in bom["components"]}
        problems += [f"SBOM lacks a direct dependency: {n}" for n in sorted(want - actual)]
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("sbom", nargs="?", help="the Python SBOM (CycloneDX JSON); needed by --write")
    args = ap.parse_args(argv)
    if args.write == args.check:
        ap.error("give exactly one of --write or --check")
    bom = json.loads(Path(args.sbom).read_text(encoding="utf-8")) if args.sbom else None
    if args.write:
        if bom is None:
            ap.error("--write needs the Python SBOM")
        NOTICES.write_text(render(bom), encoding="utf-8")
        print(f"wrote {NOTICES}")
        return 0
    problems = check(bom)
    for p in problems:
        print(p)
    if problems:
        print("Run: python tools/notices.py --write <python sbom>")
        return 1
    print("THIRD_PARTY_NOTICES.md matches pyproject.toml.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
