#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=jhpce
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=04:00:00
#SBATCH --chdir=/fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b
#SBATCH --output=/fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b/driver-%j.out
#SBATCH --no-requeue
# Scoring of the tuned-strength replication latents (R1+R2: 140 tags; W1: 50 tags), scorer 10a1ca5 with the fixed-seed LISI wrapper,
# as for the count-only refit (experiments/count_refit/SCORING.md). Queues the score arrays once (marker files), then waits until they
# have left the queue and checks that every tag has a score file. Restartable: a later segment (JW_RESUME=1) only waits and checks.
set -euo pipefail
cd /fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b
export SCORE_SIZES=experiments/count_refit_replication/score_sizes.json SCORE_CPUS=30
CR=/fastscratch/myscratch/kreid/wcd/count_refit_scoring
if [ ! -f queued_r12 ]; then
  BATCH=r12_20261203b bash score_batch.sh count_refit_replication experiments/count_refit_replication/manifest_new.tsv run1 tags_r12.txt
  cat jobids_run1.txt >> jobids_all.txt; touch queued_r12
fi
if [ ! -f queued_w1 ]; then
  BATCH=w1_20261203b bash score_batch.sh count_refit_replication_ws experiments/count_refit_replication/manifest_new.tsv run1 tags_w1.txt
  cat jobids_run1.txt >> jobids_all.txt; touch queued_w1
fi
ids=$(awk '{print $2}' jobids_all.txt | paste -sd,)
echo "arrays: $ids"
while [ -n "$(squeue -h -j "$ids" 2>/dev/null || true)" ]; do sleep 300; done
miss=0
for t in $(cat tags_r12.txt); do [ -s $CR/count_refit_replication/run1/scores/$t.csv ] || { echo "missing $t"; miss=$((miss+1)); }; done
for t in $(cat tags_w1.txt); do [ -s $CR/count_refit_replication_ws/run1/scores/$t.csv ] || { echo "missing $t"; miss=$((miss+1)); }; done
echo "missing score files: $miss of 190" | tee score_status.txt
sacct -j "$ids" -o JobID,State,ExitCode,ReqMem,MaxRSS,ElapsedRaw -P > score_sacct.txt || true
[ "$miss" -eq 0 ] && touch score_status.ok
exit "$miss"
