# Scoring the tuned-strength replication on JHPCE (2026-12-03)

Scorer, wrapper and sizes: as for the count-only refit (`experiments/count_refit/SCORING.md`), with `SCORE_SIZES=experiments/count_refit_replication/score_sizes.json`.
`score_driver.sbatch` (1 CPU, 1 GB, 4 h helper on `shared`) queues one score array per task for R1+R2 (140 tags, stage `count_refit_replication`)
and W1 (50 tags, copied to JHPCE stage `count_refit_replication_ws`, sha256-checked), waits until the arrays leave the queue, and writes
`score_status.ok` only when all 190 score files exist. It runs under job-watch (restartable: a later segment only waits and checks).

First run 2026-12-03 (driver Slurm 37777589, arrays 37777658-37777663): all 190 tasks failed in 1 s with exit 9 because the pinned preload
library `lisi_fix/fixed_random_device.so` (sha256 fda4d457...) and the scorer checkout's untracked `cluster/jhpce/score_array.sh`
(sha256 e644e232...) had been removed from fastscratch. Both were restored the same day (library from `/users/kreid/wcd_backup/`,
script from this commit's archive; sha256 checked). The budget check then refused the rerun (190/190 failed in the last batch): rerun only
after the user's go, recorded with `budget_check.py record --ack`.

Relaunch (driver staged at /fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b):
```
python budget_check.py check --budget experiments/count_refit_replication/BUDGET.json --sacct sacct.txt --cpus 1 --mem-gb 44 --time-h 2.5 --tasks 190 --concurrent 30 --est-h 0.39 --measured-h 1.22
python3 $HOME/job-watch/jw_f19836455.py start --state /fastscratch/myscratch/kreid/wcd/jw/crr_scoring_20261203b --kind slurm --script /fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b/score_driver.sbatch --workdir /fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b --time 04:00:00 --max-time 04:00:00 --restartable --signal-mode none --retries 0 --max-attempts 6 --validate "test -f /fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b/score_status.ok" --tag crr-scoring-b --max-pending-hours 48
```
then `budget_check.py record` for the driver and every array id in `/fastscratch/myscratch/kreid/wcd/count_refit_scoring/replication_driver_20261203b/jobids_all.txt`.
R3 (50 tags) is scored the same way after its fit job passes its completion check.
