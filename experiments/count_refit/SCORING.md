# Scoring the count-only refit on JHPCE

Scope: how to score the fitted latents of stage `count_refit` (and the timing-test stage `count_refit_test`) as the fits land. Scoring is inside the approved refit budget (`experiments/count_refit/BUDGET.json`: 6,000 CPU-h, at most 200 CPUs held, expires 2026-12-06).

## What is used

- Scorer: commit 10a1ca5 (tag prereg-tier12-v3), unchanged. On JHPCE it is the clean checkout `/fastscratch/myscratch/kreid/wcd/scorer_10a1ca5`; the job files `score_array.sh` are untracked there, so the checkout counts as clean.
- Wrapper: `cluster/jhpce/score_array_fixed_seed.sh` (from commit 788af05) fixes the random half of cells that scib uses for iLISI and cLISI, with `/fastscratch/myscratch/kreid/wcd/lisi_fix/fixed_random_device.so` (SHA-256 pinned in the wrapper). Every array asks for the node feature `znver2`, the node type of the earlier identity check (`docs/SCORER_EQUIVALENCE.json` on the pilot branch; not copied here). Each score row therefore carries `score_site=jhpce`, `lisi_random_device=0xFFFFFFFF` and `lisi_preload_sha256`.
- Planner: `cluster/jhpce/score_plan.py` (from commit af67f3a, extended here). It reads the manifest row of each tag, writes one list and one sbatch file per task family, and takes the prepped data file from the manifest column `counts` (`<task>__valid.h5ad` for the count-only RNA tasks, `<task>__scib.h5ad` for `atac_small_peaks` and `atac_large_peaks`). The score row carries `tag, experiment, task, arm, lam, n_latent, cond, seed, latent_sha256` plus the thirteen scIB metrics and provenance columns, the same columns as `paper/figure_data/metric_scores.csv` (that table adds `setting = arm|lam|n_latent`, built later by `paper/figure_scripts/prep_supp_figure_data.py`).
- Sizes: `experiments/count_refit/score_sizes.json` (one CPU per task; GB and wall time per task family, from measurements; see its `_note`).
- Batch script: `experiments/count_refit/score_batch.sh`.

## Commands for one batch

Prerequisite: the fits of the batch have finished and their latents are in `/fastscratch/myscratch/kreid/wcd/tier12/count_refit/latents/`. Count a latent as finished only when the fit job's completion check passes; the planner itself checks that each tag is in the manifest, that the latent file exists and that the data file exists, and each array task checks the latent's SHA-256 against the list.

1. Write the tag list of the batch (tags without a valid score file; the sweep runner's ledger or `ls latents` minus `ls $CR/count_refit/scores`), one tag per line, to `tags.txt`. Optional second column: the latent's SHA-256.
2. Make the archive of the commit that holds this folder (on the workstation, repository root):
   `git archive --format=tar.gz -o repo_$(git rev-parse HEAD).tgz HEAD cluster/jhpce configs/dataset_registry.json docs/scoring_time.csv manifests experiments/count_refit`
3. Budget check (cluster-rules `budget_check.py`, section 5): `sacct-cmd`, run that sacct on the JHPCE login node, save the text, then
   `python budget_check.py check --budget <BUDGET.json> --sacct sacct.txt --cpus 1 --mem-gb <largest GB of the batch> --time-h <largest wall of the batch> --tasks <latents in the batch> --concurrent 30 --est-h <expected CPU hours> --measured-h 1.22`
   Submit only on `allow` or `warn`; on `refuse` stop and ask the user. Largest sizes: `immune_hum_mou` 40 GB / 2.5 h; with `atac_large_peaks` 128 GB / 2.5 h.
4. Submit the helper job (1 CPU, 1 GB, 30 min, `shared`, account `jhpce`; it counts as a helper, record it under a batch name starting `helper`). Its command is the `#SBATCH` header `--partition=shared --account=jhpce --cpus-per-task=1 --mem=1G --time=00:30:00 --no-requeue` followed by
   `bash score_batch.sh count_refit manifests/count_refit.tsv scores tags.txt`
   with `repo_<sha>.tgz`, `score_batch.sh` and `tags.txt` as inputs (use `manifests/count_refit_cpu.tsv` for the 64 CPU rows). The job extracts the archive to `/fastscratch/myscratch/kreid/wcd/count_refit_scoring/repo_<sha>`, writes the lists and sbatch files to `.../count_refit/plan_<date-time>/`, queues one array per task family (at most 30 tasks run at once over all arrays: `SCORE_CPUS=30`) and prints `<sbatch file> <array id>`. Then record every array id: `budget_check.py record --budget <BUDGET.json> --job <array id> --batch scoring-<batch name>`.
5. After the arrays end, read sacct (`MaxRSS`, `ElapsedRaw`, `TotalCPU`, state). Out-of-memory tasks: raise the family's size in `score_sizes.json` within the budget's per-job limit (192 GB), commit, and queue the same tags again (a valid score file is kept, so only the missing ones run). Do not rerun a failure that is not out-of-memory or time-out before reading its log (`.../count_refit/scores/../logs/<tag>.log`, `plan_*/logs/slurm-*.out`).
6. Check the scores: one row per tag, thirteen metric columns present, batch metrics (`ASW_label/batch, PCR_batch, graph_conn, kBET, iLISI`) non-empty and in [0, 1]; empty cells are expected for `cell_cycle_conservation` and `trajectory` on the ATAC peak tasks and for `trajectory` on pancreas and lung (see the test below). Concatenate `scores/*.csv` on a compute node (the files are small, `cat` of 50 files on the login node was light), and save the table as an artifact; scratch is purged after 30 days.

Not covered by the test run: `manifests/count_refit.tsv` rows with a task other than the six tasks of `count_refit_test` (none expected); the batch script's `plan_<date-time>` folder layout (the test used the older single folder `.../count_refit_test/run1`).

## Test run on the 57 timing-test latents (2026-11-19)

- Helper job on `shared`; arrays 37147970 (atac_large_peaks), 37147971 (atac_small_peaks), 37147972 (immune_hum_mou), 37147973 (immune), 37147974 (lung), 37147975 (pancreas), 57 tasks, at most 30 at once, one CPU each, `znver2`.
- Result: 48 of 57 tasks scored, one `immune_hum_mou` task still running at the last check, 8 out of memory (7 of 7 `atac_large_peaks` at 64 GB, 1 of 10 `atac_small_peaks` at 12 GB). Scores: `experiments/count_refit/` does not hold them; they are on JHPCE in `/fastscratch/myscratch/kreid/wcd/count_refit_scoring/count_refit_test/run1/scores/` (and as a saved artifact of the session).
- Memory and time per family (sacct, completed tasks): see `score_sizes.json`, `_note`. CPU efficiency (TotalCPU / elapsed) was 0.955 to 0.979 in every family; memory used / requested was 16% for lung (12 GB asked, 1.87 GiB used; now 3 GB), 87% pancreas, 99% immune, 83% immune_hum_mou.
- The two ATAC peak sizes are provisional (see `score_sizes.json`): the peak tasks must be rerun before they count as measured.
