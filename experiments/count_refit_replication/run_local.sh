#!/bin/bash
# Workstation fits of the tuned-strength replication (ATAC small, sim1), same runner and checkout as the earlier local replication
# (experiments/sweep_replication/run_ext_local.sh on branch sweep-replication). Usage: bash run_local.sh TAGS_FILE [run_stage args]
set -euo pipefail
D=/home/kendall/experiment_data/wasserstein-critic-deconfounding; REPO=$D/code/wcd_prereg-tier12-v3; ENVS=/home/kendall/.claude-science/conda/envs
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; TAGS="$(realpath "$1")"; shift
cd $REPO
[ "$(git rev-parse HEAD)" = 10a1ca5874fbcdc033b148525b5e71d866306bdb ] || { echo bad sha; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo dirty; exit 2; }
export KMP_AFFINITY=disabled
exec $ENVS/scvi-api/bin/python scripts/run_stage.py --manifest "$HERE/manifest_new.tsv" --experiments X1 --tasks atac_small sim1 \
  --tags-file "$TAGS" --out-dir $D/tier12_v3/count_refit_replication --prepped-dir $D/prepped_scib \
  --fit-python $ENVS/scvi-api/bin/python --score-python $ENVS/wcd-kbet/bin/python --r-home $ENVS/wcd-kbet/lib/R --r-libs $D/Rlib_kbet \
  --expect-device "RTX 3080" --fit-lanes 5 --fit-threads 1 --no-score "$@"
