# Software bill of materials

Each GitHub release of Trailhead carries a CycloneDX 1.6 JSON SBOM, next to
`LICENSE`, `THIRD_PARTY_NOTICES.md` and the licence texts.

| Release file | Source |
| --- | --- |
| `trailhead-python.cdx.json` | Built by `cyclonedx-py` from a clean install of `trailhead[all-languages]`. Not committed. |
| `trailhead-licences.zip` | The texts in `sbom/licenses`. |
| `THIRD_PARTY_NOTICES.md`, `LICENSE` | Copied from the repository root. |

The Trailhead wheel holds only Trailhead code and one HTML template. It
bundles no third-party library, so there is no vendored-files SBOM and no
npm manifest. The dependencies are installed by pip and are not pinned. The
SBOM is therefore a snapshot of what an install pulled in on the day of the
build.

## What the SBOM covers

It covers this install, on Linux x86-64 with Python 3.14:

    pip install --require-hashes --no-deps --index-url https://download.pytorch.org/whl/cpu -r tools/requirements-torch.txt
    pip install -c tools/constraints-torch.txt "trailhead[all-languages]"

That is the CPU build of PyTorch (`torch 2.16.0+cpu`, pinned by hash, from the
PyTorch index only, never from PyPI) and every language extra.
`bash tools/install_runtime.sh <python>` runs both steps; CI and the SBOM
build use it. It does not cover
the default Linux install (`pip install trailhead`), which pulls the CUDA
build of PyTorch and the NVIDIA packages. Those are outside the SBOM and the
notices, and not reviewed. It does not cover other platforms, other Python
versions or the `dev` extra. `THIRD_PARTY_NOTICES.md` says the same.

## Build

    bash tools/build_sbom.sh

The script builds, then runs the licence check and the notices check, and
exits non-zero if either fails. It also writes `sbom/build/licence-texts.json`
(not committed), the licence files of every installed package, which feeds the
notices. It makes two throwaway virtual environments:
one with Trailhead and its dependencies (by `tools/install_runtime.sh`), one with the pinned tools in
`tools/requirements-sbom.txt`. Use `--generate-only` to write the files and
skip the checks when a dependency change has made the notices stale. Never
use it for a release.

The `Release assets` workflow runs the script on a `v*` tag and attaches the
files with `tools/upload_release_assets.sh`. `bash tools/upload_release_assets.sh <tag> --dry-run`
lists what would be uploaded. There is no `--clobber`: an existing asset is
never replaced silently.

## Check

    python tools/check_licenses.py     # in an environment with only trailhead and its dependencies
    python tools/notices.py --check    # the notices table names the direct dependencies
    python -m unittest discover -s tools -p "test_*.py"

CI runs these in the `Licences` workflow, on every pull request and weekly.
The check allows MIT, MIT-0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, 0BSD,
Unlicense, CC0-1.0, Apache-2.0, PSF, HPND, ZPL-2.1, TCL, BlueOak-1.0.0 and
OLDAP-2.8, alone or as an SPDX expression where every part is allowed. It
fails on GPL, AGPL, SSPL, EUPL, CC BY-SA/NC/ND, non-commercial terms, a missing
licence and anything it does not recognise. LGPL, MPL-2.0, a dual licence with
a disallowed option, and a package with no usable metadata need a
`REVIEWED_PACKAGES` entry for the exact version in `tools/check_licenses.py`.
A wheel that bundles shared libraries needs a section in `THIRD_PARTY_NOTICES.md`.

Level 1 release gate: a line in the notices that starts with OPEN names a
fact still missing. `python tools/check_notices_open.py` fails while any
remain. Both `release.yml` and `publish.yml` run it, and the PyPI jobs need
it, so no release asset and no PyPI upload goes out while one remains. The
repository moves to Level 2 before it ships any wheel, binary or image.

Because dependencies are not pinned, the check can fail on a pull request that
changes nothing: an upstream package released a new version. Review it, then
add an entry for the new version.

## When you change a dependency

1. Edit `pyproject.toml`.
2. Run the check. Add a `REVIEWED_PACKAGES` entry, with the reason, if it asks.
3. Build the SBOM and the licence texts on Windows and on Linux:
   `bash tools/build_sbom.sh --generate-only`. Keep `sbom/dist/trailhead-python.cdx.json`
   and `sbom/build/licence-texts.json` from each platform. (The `Licences`
   workflow uploads the Linux pair as the `sbom` artifact.)
4. Regenerate the notices from both:
   `python tools/notices.py --write linux-sbom.json windows-sbom.json --texts linux-texts.json --texts windows-texts.json`.
5. Run the full `bash tools/build_sbom.sh`. It now passes the checks, as CI does.
