#!/usr/bin/env bash
# Rebuild manifest_new.tsv, reused.tsv, fits_all.tsv, predictions.csv and tags/*.tags from the pinned git inputs.
# Usage (repo root): bash experiments/count_refit_replication/build.sh [OUT_DIR]     (OUT_DIR defaults to this folder)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${PYTHON:-/home/kendall/.claude-science/conda/envs/scvi-api/bin/python}" "$HERE/build_manifest.py" "${1:-$HERE}"
