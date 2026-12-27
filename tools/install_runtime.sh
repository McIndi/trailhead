#!/usr/bin/env bash
# Install trailhead[all-languages] into an environment, the way the SBOM and
# the licence check assume. Run from anywhere:
#
#     bash tools/install_runtime.sh <path to the environment's python>
#
# Step 1 installs torch alone, from the PyTorch CPU index only (no PyPI
# fallback), by hash. Step 2 installs everything else from PyPI with a
# constraint that cannot be met from PyPI, so torch is never resolved there.
set -euo pipefail

py="${1:?usage: install_runtime.sh <python>}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$root"
# Relative paths, because Windows pip does not read Git Bash paths.
python -m pip --python "$py" install -q --require-hashes --no-deps \
  --index-url https://download.pytorch.org/whl/cpu \
  -r tools/requirements-torch.txt
python -m pip --python "$py" install -q \
  -c tools/constraints-torch.txt ".[all-languages]"
