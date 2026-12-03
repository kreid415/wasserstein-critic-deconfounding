#!/bin/bash
# Body of the 1-CPU / 1-GB helper job that plans and queues the score arrays of one batch of finished latents (JHPCE, `shared`).
# Usage (inside the helper job; the working directory holds repo_<sha>.tgz, a `git archive` of the commit):
#   bash score_batch.sh STAGE MANIFEST RUN [TAGFILE]
#   STAGE     count_refit | count_refit_test (latents in /fastscratch/myscratch/kreid/wcd/tier12/STAGE/latents)
#   MANIFEST  manifests/count_refit.tsv | manifests/count_refit_cpu.tsv | manifests/count_refit_test.tsv (in the archive)
#   RUN       scores go to $CR/STAGE/RUN/scores/<tag>.csv (one folder for all batches, so a valid file is never scored again);
#             use a new RUN only to score the same latents again. Lists, sbatch files and logs of this batch go to
#             $CR/STAGE/plan_<BATCH>/ (BATCH defaults to the date and time), so a later batch never overwrites the list of a
#             running array.
#   SCORE_SIZES (env, optional) sizes file relative to the archive root; default experiments/count_refit/score_sizes.json
#   TAGFILE   optional list of tags (one per line); default = every latent in the stage that has no valid score file yet is
#             planned (score_array.sh skips a valid file, so listing it again is harmless)
# Prints "<sbatch file> <slurm array id>" per task family; add every id to the budget ledger (SCORING.md step 4).
set -euo pipefail
STAGE=${1:?stage}; MANIFEST=${2:?manifest}; RUN=${3:?run}; TAGFILE=${4:-}
WCD=/fastscratch/myscratch/kreid/wcd; CR=$WCD/count_refit_scoring
SHA=$(basename "$(ls repo_*.tgz | head -1)" .tgz); SHA=${SHA#repo_}
R=$CR/repo_$SHA; mkdir -p "$R" && tar xzf "repo_$SHA.tgz" -C "$R"
PY=$HOME/envs/wcd-score/bin/python
LAT=$WCD/tier12/$STAGE/latents; BASE=$CR/$STAGE; OUT=$BASE/plan_${BATCH:-$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
if [ -n "$TAGFILE" ]; then cp "$TAGFILE" "$OUT/tags_$RUN.txt"; else ls "$LAT" | grep '[.]npz$' | sed 's/[.]npz$//' | sort > "$OUT/tags_$RUN.txt"; fi
echo "latents planned: $(wc -l < "$OUT/tags_$RUN.txt")"
$PY "$R/cluster/jhpce/score_plan.py" --manifest "$R/$MANIFEST" --tags "$OUT/tags_$RUN.txt" --latents-dir "$LAT" \
  --prepped-dir $WCD/prepped_scib --out-dir "$OUT" --run "../$RUN" --cpus "${SCORE_CPUS:-30}" \
  --sizes "$R/${SCORE_SIZES:-experiments/count_refit/score_sizes.json}" --scorer-repo $WCD/scorer_10a1ca5 \
  --fixed-seed-lib $WCD/lisi_fix/fixed_random_device.so --constraint znver2
# sbatch inside a batch job inherits SLURM_* / SBATCH_* variables: drop them so each array keeps its own request
for v in $(env | grep -o '^SLURM_[A-Za-z0-9_]*' || true) $(env | grep -o '^SBATCH_[A-Za-z0-9_]*' || true); do unset "$v"; done
: > "$OUT/jobids_$RUN.txt"
for f in "$OUT"/score_*.sbatch; do echo "$(basename "$f") $(sbatch --parsable "$f")" | tee -a "$OUT/jobids_$RUN.txt"; done
cp "$OUT/jobids_$RUN.txt" "$OUT/tags_$RUN.txt" ./
