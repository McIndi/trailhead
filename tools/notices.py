"""Write or check THIRD_PARTY_NOTICES.md.

    python tools/notices.py --write <sbom>... --texts <licence-texts.json>...
    python tools/notices.py --check [sbom/dist/trailhead-python.cdx.json]

Trailhead is a library on PyPI. Its wheel holds only Trailhead code, so the
dependencies are installed by pip and are not pinned here. The table lists
every package in the SBOMs (direct and transitive) with its declared licence,
followed by the licence files each package ships. --write takes one SBOM and
one licence-texts file per platform. The check passes when the table lists
every direct dependency named in pyproject.toml (base list and extras, not
dev) and, given SBOMs, every package in them. It does not need the SBOM tools.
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
# Licence texts copied by hand from upstream for packages whose wheel ships none.
SUPPLIED = ROOT / "sbom" / "supplied" / "supplied.json"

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
copied into it. Their versions are not pinned.

## What the SBOM and these notices cover

Each release carries a software bill of materials, `trailhead-python.cdx.json`
(CycloneDX 1.6 JSON). It lists every package, direct and indirect, that this
command sequence installs on Linux x86-64 with Python 3.14, the day the
release is built (`tools/install_runtime.sh`):

    pip install --require-hashes --no-deps --index-url https://download.pytorch.org/whl/cpu -r tools/requirements-torch.txt
    pip install -c tools/constraints-torch.txt "trailhead[all-languages]"

So it covers the CPU build of PyTorch (`torch 2.16.0+cpu`, pinned by hash) and
every language extra. It does not cover the default Linux
install, `pip install trailhead`, which pulls the CUDA build of PyTorch and
the NVIDIA packages with it. Those packages are outside the SBOM, outside
this file, and not reviewed. It also does not cover other platforms, other
Python versions or the `dev` extra. The Windows-only package `colorama` is in
the notices because the notices were written from a Windows build and a Linux
build together.

The packages are listed under Dependencies, each with its declared licence.
The licence text follows under Licence texts, taken from the files in each
installed package. Build and check instructions are in `sbom/README.md`.

This file is checked against `pyproject.toml` and the SBOM by
`python tools/notices.py --check`. Do not edit the generated parts by hand:
run `python tools/notices.py --write <sbom> --texts <licence texts>`.

## Licence terms that need attention

* MPL-2.0: `pathspec` and `tqdm` (`tqdm` is MPL-2.0 AND MIT). Both stay
  separate, unmodified pip packages. Sources: https://github.com/cpburnz/python-pathspec
  and https://github.com/tqdm/tqdm. Changes to MPL files, if ever made, must
  be published.
* Apache-2.0 components are not modified. Their NOTICE files, where they
  have one, are in the licence texts below.
* BSL-1.0 (Boost Software License 1.0): part of the torch licence
  expression, allowed. Text: `licenses/bsl-1.0.txt`, in
  `trailhead-licences.zip` with each release.
* LGPL-2.1-or-later: `libquadmath` in the Linux scipy wheel, a separate
  shared library in `scipy.libs`, unmodified, so a user can replace it. Text:
  `licenses/lgpl-2.1.txt`, in `trailhead-licences.zip` with each release.
  Source tree, not a version: https://gcc.gnu.org/git/?p=gcc.git;a=tree;f=libquadmath

## Bundled shared libraries (known)

`tools/check_licenses.py` fails if a wheel with a `*.libs` or `*.dylibs`
folder has no section here. These are the facts read from the wheels. They
are not a full inventory (see Known gaps).

### numpy

* `libscipy_openblas64_` (OpenBLAS and LAPACK): BSD-3-Clause and BSD-3-Clause-Open-MPI.
* `msvcp140` (Windows): Microsoft Visual C++ Redistributable, unmodified inside the wheel.

### scipy

* `libscipy_openblas` (OpenBLAS and LAPACK): BSD-3-Clause and BSD-3-Clause-Open-MPI.
* `libgfortran` (Linux): GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1.
  Texts: `licenses/gpl-3.0.txt` and `licenses/gcc-runtime-exception-3.1.txt`.
* `libquadmath` (Linux): LGPL-2.1-or-later, see above.

### scikit-learn

* `libgomp` (Linux): GPL-3.0-or-later WITH GCC Runtime Library Exception 3.1.
  Texts: `licenses/gpl-3.0.txt` and `licenses/gcc-runtime-exception-3.1.txt`.
* `msvcp140`, `vcomp140` (Windows): Microsoft Visual C++ runtime, unmodified inside the wheel.

## Rulings on torch (Grant)

* torch 2.16.0 (PyPI) and 2.16.0+cpu declare the expression "Apache-2.0 AND
  Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND
  BSL-1.0 AND ISC AND MIT AND Zlib". BSL-1.0 (Boost Software License 1.0) is
  allowed. Its text is `licenses/bsl-1.0.txt` in `trailhead-licences.zip`.
* Each WITH pair needs its own allow-list entry. The checker knows one:
  "Apache-2.0 WITH LLVM-exception", which only adds permissions. Any other
  WITH pair fails. In an AND expression every term must pass alone, and an
  allowed WITH pair counts as one term.
* The answers for 2.16.0 cover 2.16.0+cpu. It has its own entry in
  `REVIEWED_PACKAGES` (exact version string `2.16.0+cpu`) with these
  conditions. torch is pinned by hash in `tools/requirements-torch.txt`. It
  comes from https://download.pytorch.org/whl/cpu only, as an explicit
  index with no fallback to PyPI. No other package resolves from that index,
  and torch cannot resolve from PyPI by name, because the constraint
  `torch==2.16.0+cpu` in `tools/constraints-torch.txt` has a local version PyPI
  lacks. `tools/install_runtime.sh` does this, and CI and the SBOM build use it.
* The libraries inside `torch/lib` are not listed. At Level 1 the declared
  expression plus the licence files in the package are enough. That holds
  while the Trailhead wheel is pure Python and only declares torch as a
  dependency. If Trailhead ever ships an image, a bundle or a wheel that
  contains torch or other compiled code, a `torch/lib` inventory is needed
  at Level 2.

## Known gaps (Level 2)

These are not built yet. The repository moves to Level 2 before it ships any
wheel, binary or image of its own. Until then: the libgfortran and libgomp
GCC versions and source URLs; LGPL source delivery for scipy `libquadmath`;
the Microsoft runtime licence text and whether `vcomp140` falls under the same
terms as `msvcp140`; full native-library inventories for the Windows and
macOS wheels; an inventory of the CUDA install and its NVIDIA packages;
digests of each release artefact; and per-platform wheel inventories for
every dependency. This is not a question about torch: Grant's rulings above
stand.

The next line is the publish boundary. `tools/check_notices_open.py` fails
while it stands, and `release.yml` and `publish.yml` both run that check, so
no release asset and no PyPI upload goes out. Remove the line only in the
pull request that completes the Level 2 items.

* OPEN: Level 2 before any release or PyPI upload: the native-library inventories (libgfortran, libgomp, `torch/lib`, Windows and macOS wheels), the CUDA and NVIDIA package inventory, the digest of each release artefact, and the per-platform wheel inventories are not done. Do the Level 2 follow-up, then remove this line.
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


def _components(boms: list[dict]) -> dict[str, dict]:
    """Union of the components of the given SBOMs, by normalised name."""
    found: dict[str, dict] = {}
    for bom in boms:
        for c in bom["components"]:
            found.setdefault(_norm(c["name"]), {"name": c["name"], "licence": _lic(c)})
    return found


def _fence(text: str) -> str:
    longest = max([len(m) for m in re.findall(r"~+", text)] + [2])
    return "~" * (longest + 1)


def render(boms: list[dict], texts: list[dict]) -> str:
    comps = _components(boms)
    direct = set(direct_dependencies())
    missing = sorted(d for d in direct if d not in comps)
    if missing:
        raise SystemExit(f"in pyproject.toml but not in the SBOM: {', '.join(missing)}")
    have_text: dict[str, list[dict]] = {}
    for table in texts:
        for key, entry in table.items():
            if entry["files"] and key not in have_text:
                have_text[key] = entry["files"]
    supplied = json.loads(SUPPLIED.read_text(encoding="utf-8")) if SUPPLIED.exists() else {}
    for key, entry in supplied.items():
        if key in comps and key not in have_text:
            text = (SUPPLIED.parent / entry["file"]).read_text(encoding="utf-8").replace("\r\n", "\n")
            have_text[key] = [{"path": f"upstream LICENSE at {entry['version']}, {entry['source']}", "text": text}]
    out = [HEADER, "## Dependencies\n",
           "| Name | Kind | Declared licence | Used under |",
           "| --- | --- | --- | --- |"]
    for key in sorted(comps, key=str.lower):
        c = comps[key]
        kind = "Direct" if key in direct else "Transitive"
        out.append(f"| {c['name']} | {kind} | {c['licence']} | {USED_UNDER.get(key, '')} |")
    # Licence texts: one block per distinct text, with every package that ships it.
    blocks: dict[str, dict] = {}
    no_text = []
    for key in sorted(comps, key=str.lower):
        files = have_text.get(key)
        if not files:
            no_text.append(key)
            continue
        for f in files:
            blk = blocks.setdefault(f["text"], {"who": [], "text": f["text"]})
            label = f"{comps[key]['name']} ({f['path']})"
            if label not in blk["who"]:
                blk["who"].append(label)
    out += ["", "## Licence texts", "",
            "Each text is a file shipped in the installed package. Identical texts are given once.", ""]
    for blk in sorted(blocks.values(), key=lambda b: b["who"][0].lower()):
        fence = _fence(blk["text"])
        out += ["Shipped by: " + "; ".join(blk["who"]), "", fence, blk["text"].strip("\n"), fence, ""]
    for key in no_text:
        out.append(f"* OPEN: {comps[key]['name']}: no licence file in the installed package; "
                   f"the declared licence is {comps[key]['licence']}. Find the real text.")
    out += ["", "## Reviewed packages", "",
            "Each entry is in `REVIEWED_PACKAGES` in `tools/check_licenses.py`, "
            "by exact version. A new version needs a new entry.", ""]
    for (name, ver), why in sorted(check_licenses.REVIEWED_PACKAGES.items()):
        out.append(f"* `{name} {ver}`: {why}")
    return "\n".join(out) + "\n"


def table_rows(text: str) -> list[tuple[str, str]]:
    """(normalised name, kind) for each row of the Dependencies table."""
    found = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_table = line.strip() == "## Dependencies"
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if in_table and line.startswith("|") and len(cells) == 4 \
                and cells[0] not in ("Name", "---"):
            found.append((_norm(cells[0]), cells[1]))
    return found


def check(boms: list[dict] | None) -> list[str]:
    """The notices must list every direct dependency as Direct and no removed
    one, and, given SBOMs, every package in them. Extra Transitive rows are
    allowed: they come from another platform's build."""
    if not NOTICES.exists():
        return ["THIRD_PARTY_NOTICES.md is missing"]
    rows = table_rows(NOTICES.read_text(encoding="utf-8"))
    names = {n for n, _ in rows}
    direct_rows = {n for n, k in rows if k == "Direct"}
    want = set(direct_dependencies())
    problems = [f"notices lack a direct dependency: {n}" for n in sorted(want - direct_rows)]
    problems += [f"notices list a direct dependency that is not in pyproject.toml: {n}"
                 for n in sorted(direct_rows - want)]
    for bom in boms or []:
        actual = {_norm(c["name"]) for c in bom["components"]}
        problems += [f"SBOM package without a notice: {n}" for n in sorted(actual - names)]
        problems += [f"SBOM lacks a direct dependency: {n}" for n in sorted(want - actual)]
    return sorted(set(problems))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--texts", action="append", default=[],
                    help="licence-texts.json from tools/collect_licence_texts.py (repeat per platform)")
    ap.add_argument("sbom", nargs="*", help="Python SBOMs (CycloneDX JSON); --write takes one per platform")
    args = ap.parse_args(argv)
    if args.write == args.check:
        ap.error("give exactly one of --write or --check")
    boms = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.sbom]
    if args.write:
        if not boms or not args.texts:
            ap.error("--write needs at least one SBOM and one --texts file")
        texts = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.texts]
        NOTICES.write_text(render(boms, texts), encoding="utf-8")
        print(f"wrote {NOTICES}")
        return 0
    problems = check(boms)
    for p in problems:
        print(p)
    if problems:
        print("Run: python tools/notices.py --write <sbom> --texts <licence texts>")
        return 1
    print("THIRD_PARTY_NOTICES.md matches pyproject.toml and the SBOM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
