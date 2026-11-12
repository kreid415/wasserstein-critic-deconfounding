#!/usr/bin/env bash
# Since Pass 35 (2026-11-12) the copies of the sweep analysis and biology check tables in paper/figure_data are made, checked and
# recorded in MANIFEST.sha256 by paper/figure_scripts/copy_sweep_tables.py, which holds the source folders; this file stays so that
# the commands of earlier change logs still run. Run from the repository root on the workstation.
set -euo pipefail
"${PY:-python}" "$(dirname "$0")/copy_sweep_tables.py"
