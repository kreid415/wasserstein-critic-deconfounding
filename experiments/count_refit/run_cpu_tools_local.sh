#!/bin/bash
# Count-only refit CPU tool fits (64 rows, manifests/count_refit_cpu.tsv): Harmony/Scanorama/PCA on the 4 count-only RNA tasks.
# Same runner, env (wcd-kbet) and thread pinning (1) as the original X13 tool fits. One process per task.
set -u
REPO=/home/kendall/offload_work/wcd_count_refit
OUT=/home/kendall/experiment_data/wasserstein-critic-deconfounding/count_refit_cpu
PREP=/home/kendall/experiment_data/wasserstein-critic-deconfounding/prepped_scib
export PATH=/home/kendall/.claude-science/conda/envs/wcd-kbet/bin:$PATH KMP_AFFINITY=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p $OUT/logs
cd $REPO
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "REFUSED: repo has uncommitted changes" > $OUT/logs/run.log; exit 2; fi
{ echo "start $(date +%Y-%m-%dT%H:%M:%S%z) git $(git rev-parse HEAD) host $(hostname)"; conda list -p /home/kendall/.claude-science/conda/envs/wcd-kbet --export > $OUT/logs/env_wcd-kbet.txt 2>/dev/null || pip freeze > $OUT/logs/env_wcd-kbet.txt; } >> $OUT/logs/run.log
python scripts/fingerprint_prepped.py --dir $PREP --glob '*__valid.h5ad' --compare docs/prepped_fingerprints_valid.json >> $OUT/logs/run.log 2>&1 || { echo "REFUSED: prepped fingerprints differ from JHPCE copies" >> $OUT/logs/run.log; exit 3; }
for t in pancreas lung immune immune_hum_mou; do
  python scripts/run_cpu_baselines.py --manifest manifests/count_refit_cpu.tsv --prepped-dir $PREP --out-dir $OUT \
     --task $t --threads 1 --skip-existing > $OUT/logs/$t.log 2>&1 &
  echo "$t pid $!" >> $OUT/logs/run.log
done
fail=0
for j in $(jobs -p); do wait $j || fail=$((fail+1)); done
cd $OUT/latents && sha256sum *.npz > ../MANIFEST.sha256
echo "end $(date +%Y-%m-%dT%H:%M:%S%z) failed_tasks $fail latents $(ls $OUT/latents/*.npz | wc -l)" >> $OUT/logs/run.log
