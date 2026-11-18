# Count-only refit timing test (JHPCE)

Purpose: measure run time, memory and GPU use of one fit of every method on every new task, to size the full count-only refit budget (separate approval).

- Manifest: `manifests/count_refit_test.tsv` (60 rows, experiment id CT): 10 methods (conditioned scVI; JS discriminator, reference, pooled, barycenter critics, MMD, Sinkhorn at strength 10; scvi-tools adversary; scANVI; sysVI cycle weight 5) x 6 tasks (count-only pancreas, lung, immune, human-mouse immune; ATAC small and large with all peaks); conditioned decoder; seed 100; epochs = scvi-tools rule on each task's cell count.
- Fitting code: unchanged from tag prereg-tier12-v3 (10a1ca5). This branch adds the ATAC peak tasks to `scripts/prep_scib_task.py`, per-job manifests in `cluster/jhpce/prod_command.py` (jobs ctA, ctB), a count-only fingerprint check in `cluster/jhpce/prod_fit_job.sh`, the fingerprints of the new data files and this folder.
- Data: `prep_scib_task.py --counts valid` (RNA, prep code 9bdff38) and `--counts scib` for the peak tasks (f84968b on manuscript-bmc; same change as here). Source: scIB figshare article 12420968. Fingerprints: `docs/prepped_fingerprints_scib.json` (now including the two peak files) and `docs/prepped_fingerprints_valid.json`.
- Jobs: ctA = atac_large_peaks, immune_hum_mou, lung (1 L40S, 10 CPU, 160 GB, 12 h); ctB = atac_small_peaks, immune, pancreas (1 L40S, 10 CPU, 64 GB, 12 h). Submit plan: `python cluster/jhpce/prod_command.py --expected-sha <commit> --job ctA --walltime 12:00:00 --mem 160G`.
- Budget: `BUDGET.json` (checked before every submit with the cluster-rules budget_check.py; job ids in `BUDGET.jobs.jsonl`).
- Scoring: on the workstation after harvest, as for the earlier JHPCE fits.
