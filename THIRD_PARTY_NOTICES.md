# Third-party notices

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

## Direct dependencies

| Name | Declared licence | Used under |
| --- | --- | --- |
| fastapi | MIT |  |
| pathspec | Mozilla Public License 2.0 (MPL 2.0) |  |
| ruamel.yaml | MIT |  |
| sentence-transformers | Apache-2.0 |  |
| sqliteai-vector | Apache-2.0 |  |
| tree-sitter | MIT |  |
| tree-sitter-bash | MIT |  |
| tree-sitter-c | MIT |  |
| tree-sitter-c-sharp | MIT |  |
| tree-sitter-cpp | MIT |  |
| tree-sitter-go | MIT |  |
| tree-sitter-html | MIT |  |
| tree-sitter-java | MIT |  |
| tree-sitter-javascript | MIT |  |
| tree-sitter-php | MIT |  |
| tree-sitter-python | MIT |  |
| tree-sitter-ruby | MIT |  |
| tree-sitter-rust | MIT |  |
| tree-sitter-typescript | MIT |  |
| uvicorn | BSD-3-Clause |  |
| watchfiles | MIT |  |

## Reviewed packages

Each entry is in `REVIEWED_PACKAGES` in `tools/check_licenses.py`, by exact version. A new version needs a new entry.

* `pathspec 1.1.1`: MPL-2.0. Used unmodified as an installed package. No MPL file is changed. Source: https://github.com/cpburnett/python-pathspec.
* `scipy 1.18.1`: The License field is the BSD-3-Clause text followed by the texts of bundled code; the classifier says BSD License. The Linux wheel bundles LGPL libquadmath (LGPL-2.1-or-later) as a separate shared library in scipy.libs, unmodified, replaceable. Its libgfortran is GPL-3.0-or-later with the GCC Runtime Library Exception. See THIRD_PARTY_NOTICES.md.
* `torch 2.16.0`: The licence expression joins Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT and Zlib. Every part is on the allow list; the checker rejects the LLVM-exception clause. Installed unmodified by pip, not bundled. Files in torch/lib are listed as OPEN in THIRD_PARTY_NOTICES.md.
* `tqdm 4.70.2`: MPL-2.0 AND MIT. Used unmodified as an installed package. No MPL file is changed. Source: https://github.com/tqdm/tqdm.
