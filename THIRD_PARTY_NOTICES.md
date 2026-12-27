# Third-party notices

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
command installs on Linux x86-64 with Python 3.14, the day the release is
built:

    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install "trailhead[all-languages]"

So it covers the CPU build of PyTorch (`torch 2.16.0+cpu` when this file was
written) and every language extra. It does not cover the default Linux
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

## Open questions

These are the OPEN lines. Each names a package, a version and a question for
Grant. They are allowed in this source repository. `tools/check_notices_open.py`
fails while any remain, and both release workflows run it, so no release and
no PyPI upload goes out until they are answered.

* OPEN: torch 2.16.0 (PyPI wheel, as installed on Windows and macOS): the package metadata declares "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib". BSL-1.0 (Boost) is not on the allow list. Is BSL-1.0 allowed, and if not, what is the review step for it?
* OPEN: torch 2.16.0 (PyPI wheel): the declared expression uses the WITH exception "LLVM-exception", which the checker rejects by design. Is Apache-2.0 WITH LLVM-exception allowed when it is one part of an AND expression, or does each WITH exception need its own policy entry?
* OPEN: torch 2.16.0+cpu (the CPU build from https://download.pytorch.org/whl/cpu, the build the SBOM and CI use on Linux): it declares the same expression as 2.16.0 and ships the same licence files. Do the answers for 2.16.0 cover this build, or must the +cpu build be reviewed on its own, given that it comes from an index other than PyPI?
* OPEN: torch 2.16.0 and 2.16.0+cpu: the metadata expression is a combined list for everything torch includes, and the wheel keeps its own libraries in `torch/lib`, outside any `*.libs` folder. Is the declared expression plus the licence files in the package enough for Level 1, or must the libraries in `torch/lib` be listed?

## Known gaps (Level 2)

These are not built yet. The repository moves to Level 2 before it ships any
wheel, binary or image of its own. Until then: the libgfortran and libgomp
GCC versions and source URLs; LGPL source delivery for scipy `libquadmath`;
the Microsoft runtime licence text and whether `vcomp140` falls under the same
terms as `msvcp140`; full native-library inventories for the Windows and
macOS wheels; an inventory of the CUDA install and its NVIDIA packages;
digests of each release artefact; and per-platform wheel inventories for
every dependency.

## Dependencies

| Name | Kind | Declared licence | Used under |
| --- | --- | --- | --- |
| annotated-doc | Transitive | MIT |  |
| annotated-types | Transitive | MIT |  |
| anyio | Transitive | MIT |  |
| click | Transitive | BSD-3-Clause |  |
| cloudpickle | Transitive | BSD-3-Clause |  |
| colorama | Transitive | BSD License |  |
| fastapi | Direct | MIT |  |
| filelock | Transitive | MIT |  |
| fsspec | Transitive | BSD-3-Clause |  |
| h11 | Transitive | MIT |  |
| hf-xet | Transitive | Apache-2.0 |  |
| httpcore2 | Transitive | BSD-3-Clause |  |
| httpx2 | Transitive | BSD-3-Clause |  |
| huggingface_hub | Transitive | Apache-2.0; Apache Software License |  |
| idna | Transitive | BSD-3-Clause |  |
| Jinja2 | Transitive | BSD License |  |
| joblib | Transitive | BSD-3-Clause |  |
| kernels | Transitive | Apache-2.0 |  |
| markdown-it-py | Transitive | MIT |  |
| MarkupSafe | Transitive | BSD-3-Clause |  |
| mdurl | Transitive | MIT |  |
| mpmath | Transitive | BSD License |  |
| narwhals | Transitive | MIT |  |
| networkx | Transitive | BSD-3-Clause |  |
| numpy | Transitive | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |  |
| opentelemetry-api | Transitive | Apache-2.0 |  |
| packaging | Transitive | Apache-2.0 OR BSD-2-Clause |  |
| pathspec | Direct | Mozilla Public License 2.0 (MPL 2.0) |  |
| pydantic | Transitive | MIT |  |
| pydantic_core | Transitive | MIT |  |
| Pygments | Transitive | BSD-2-Clause |  |
| PyYAML | Transitive | MIT |  |
| regex | Transitive | Apache-2.0 AND CNRI-Python |  |
| rich | Transitive | MIT |  |
| ruamel.yaml | Direct | MIT |  |
| safetensors | Transitive | Apache Software License |  |
| scikit-learn | Transitive | BSD-3-Clause |  |
| scipy | Transitive | BSD License |  |
| sentence-transformers | Direct | Apache-2.0 |  |
| setuptools | Transitive | MIT |  |
| shellingham | Transitive | ISC |  |
| sqliteai-vector | Direct | Apache-2.0 |  |
| starlette | Transitive | BSD-3-Clause |  |
| sympy | Transitive | BSD License |  |
| threadpoolctl | Transitive | BSD-3-Clause |  |
| tokenizers | Transitive | Apache Software License |  |
| tomlkit | Transitive | MIT |  |
| torch | Transitive | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |  |
| tqdm | Transitive | MPL-2.0 AND MIT |  |
| trailhead | Transitive | MIT |  |
| transformers | Transitive | unknown |  |
| tree-sitter | Direct | MIT |  |
| tree-sitter-bash | Direct | MIT |  |
| tree-sitter-c | Direct | MIT |  |
| tree-sitter-c-sharp | Direct | MIT |  |
| tree-sitter-cpp | Direct | MIT |  |
| tree-sitter-go | Direct | MIT |  |
| tree-sitter-html | Direct | MIT |  |
| tree-sitter-java | Direct | MIT |  |
| tree-sitter-javascript | Direct | MIT |  |
| tree-sitter-php | Direct | MIT |  |
| tree-sitter-python | Direct | MIT |  |
| tree-sitter-ruby | Direct | MIT |  |
| tree-sitter-rust | Direct | MIT |  |
| tree-sitter-typescript | Direct | MIT |  |
| truststore | Transitive | MIT |  |
| typer | Transitive | MIT |  |
| typing_extensions | Transitive | PSF-2.0 |  |
| typing-inspection | Transitive | MIT |  |
| uvicorn | Direct | BSD-3-Clause |  |
| watchfiles | Direct | MIT |  |

## Licence texts

Each text is a file shipped in the installed package. Identical texts are given once.

* OPEN: annotated-doc: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: annotated-types: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: anyio: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: click: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: cloudpickle: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: colorama: no licence file in the installed package; the declared licence is BSD License. Find the real text.
* OPEN: fastapi: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: filelock: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: fsspec: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: h11: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: hf-xet: no licence file in the installed package; the declared licence is Apache-2.0. Find the real text.
* OPEN: httpcore2: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: httpx2: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: huggingface_hub: no licence file in the installed package; the declared licence is Apache-2.0; Apache Software License. Find the real text.
* OPEN: idna: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: Jinja2: no licence file in the installed package; the declared licence is BSD License. Find the real text.
* OPEN: joblib: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: kernels: no licence file in the installed package; the declared licence is Apache-2.0. Find the real text.
* OPEN: markdown-it-py: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: MarkupSafe: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: mdurl: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: mpmath: no licence file in the installed package; the declared licence is BSD License. Find the real text.
* OPEN: narwhals: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: networkx: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: numpy: no licence file in the installed package; the declared licence is BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0. Find the real text.
* OPEN: opentelemetry-api: no licence file in the installed package; the declared licence is Apache-2.0. Find the real text.
* OPEN: packaging: no licence file in the installed package; the declared licence is Apache-2.0 OR BSD-2-Clause. Find the real text.
* OPEN: pathspec: no licence file in the installed package; the declared licence is Mozilla Public License 2.0 (MPL 2.0). Find the real text.
* OPEN: pydantic: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: pydantic_core: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: Pygments: no licence file in the installed package; the declared licence is BSD-2-Clause. Find the real text.
* OPEN: PyYAML: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: regex: no licence file in the installed package; the declared licence is Apache-2.0 AND CNRI-Python. Find the real text.
* OPEN: rich: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: ruamel.yaml: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: safetensors: no licence file in the installed package; the declared licence is Apache Software License. Find the real text.
* OPEN: scikit-learn: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: scipy: no licence file in the installed package; the declared licence is BSD License. Find the real text.
* OPEN: sentence-transformers: no licence file in the installed package; the declared licence is Apache-2.0. Find the real text.
* OPEN: setuptools: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: shellingham: no licence file in the installed package; the declared licence is ISC. Find the real text.
* OPEN: sqliteai-vector: no licence file in the installed package; the declared licence is Apache-2.0. Find the real text.
* OPEN: starlette: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: sympy: no licence file in the installed package; the declared licence is BSD License. Find the real text.
* OPEN: threadpoolctl: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: tokenizers: no licence file in the installed package; the declared licence is Apache Software License. Find the real text.
* OPEN: tomlkit: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: torch: no licence file in the installed package; the declared licence is Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib. Find the real text.
* OPEN: tqdm: no licence file in the installed package; the declared licence is MPL-2.0 AND MIT. Find the real text.
* OPEN: trailhead: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: transformers: no licence file in the installed package; the declared licence is unknown. Find the real text.
* OPEN: tree-sitter: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-bash: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-c: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-c-sharp: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-cpp: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-go: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-html: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-java: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-javascript: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-php: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-python: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-ruby: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-rust: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: tree-sitter-typescript: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: truststore: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: typer: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: typing_extensions: no licence file in the installed package; the declared licence is PSF-2.0. Find the real text.
* OPEN: typing-inspection: no licence file in the installed package; the declared licence is MIT. Find the real text.
* OPEN: uvicorn: no licence file in the installed package; the declared licence is BSD-3-Clause. Find the real text.
* OPEN: watchfiles: no licence file in the installed package; the declared licence is MIT. Find the real text.

## Reviewed packages

Each entry is in `REVIEWED_PACKAGES` in `tools/check_licenses.py`, by exact version. A new version needs a new entry.

* `pathspec 1.1.1`: MPL-2.0. Used unmodified as an installed package. No MPL file is changed. Source: https://github.com/cpburnz/python-pathspec.
* `scipy 1.18.1`: The License field is the BSD-3-Clause text followed by the texts of bundled code; the classifier says BSD License. The Linux wheel bundles LGPL libquadmath (LGPL-2.1-or-later) as a separate shared library in scipy.libs, unmodified, replaceable. Its libgfortran is GPL-3.0-or-later with the GCC Runtime Library Exception. See THIRD_PARTY_NOTICES.md.
* `torch 2.16.0`: Provisional. The licence expression joins Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT and Zlib. BSL-1.0 is not on the allow list and the checker rejects the WITH clause. Entered only so the source build can run while the questions are open; see the OPEN lines for torch in THIRD_PARTY_NOTICES.md. They block every release.
* `torch 2.16.0+cpu`: Provisional. The CPU build from the PyTorch index. Same expression and same open questions as torch 2.16.0; see the OPEN lines for torch in THIRD_PARTY_NOTICES.md. They block every release.
* `tqdm 4.70.2`: MPL-2.0 AND MIT. Used unmodified as an installed package. No MPL file is changed. Source: https://github.com/tqdm/tqdm.
