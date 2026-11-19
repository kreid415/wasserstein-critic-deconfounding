# Count-only refit: run plan and budget (draft for approval, 19 November 2026)

## What is fitted (1,851 GPU fits + 64 CPU fits)

Rows are copied from the sweep's design of record. Only the data file, task name, epochs and experiment id change; tags are recomputed. The builder is `scripts/build_count_refit_manifest.py` on branch `count-refit`.

| Part | Tasks | Fits |
|---|---|---|
| Penalty sweep: six penalties x full strength grid x seeds 100-102 x both decoders, plus conditioned and unconditioned scVI | count-only pancreas, lung, immune, human-mouse immune | 1,521 |
| GPU tools: scvi-tools adversary (5 seeds), scANVI (5 seeds), sysVI (6 cycle weights x 5 seeds) | same four | 160 |
| CPU tools: Harmony and Scanorama (tuned at 10 dims + default size), PCA 10/50 | same four | 64 |
| ATAC peak check, conditioned decoder: each penalty at its tuned gene-activity strength and one grid step either side x 3 seeds; conditioned scVI x 3; scvi-tools adversary and scANVI x 5 seeds; sysVI 6 cycle weights x 3 seeds | ATAC small and large peaks | 170 |

The standardised MMD/Sinkhorn variants are not included (user decision 2026-11-18). They become a second wave only if the pilot changes Figure 5a.

## Jobs (JHPCE, L40S, at most 5 at once)

Rows are split into five jobs with disjoint tags. Each job's load is balanced using the minutes measured in the timing test. Two jobs may share a task, because the concurrency check now compares tags instead of tasks (user decision 2026-11-19; tested).

| Job | Fits | Fits at once | Lane-hours | GPU-hours | Memory | Time limit |
|---|---|---|---|---|---|---|
| cr1-cr4 (RNA tasks + ATAC small peaks, mixed) | 414-469 each | 8 | 379 each | 47 each | 128 GB | 72 h |
| cpL (ATAC large peaks) | 85 | 3 | 148 | 49 | 192 GB | 72 h |
| Total | 1,851 | | 1,664 | 239 | | |

- **Expected run time:** about 2 days per job once all five are running, plus 0-12 h queue wait.
- **Limits of the estimate:** the minutes are from one fit per method at strength 10 with 8 fits per card, so strengths that run longer or shorter make it approximate. ATAC-large-peaks tool fits use estimated minutes until the rerun (Slurm 37145732) finishes.
- **Time limit:** a job that reaches 72 h is resubmitted unchanged; finished fits are kept.

## Scoring

Scoring uses the fixed-seed JHPCE scoring wrapper used for the replication, with scorer 10a1ca5.
- **Jobs:** CPU job arrays on `shared` run alongside the fits, with at most 150 CPUs held.
- **Cost:** about 1,900 latents at 10-50 min each.

## Proposed budget (experiments/count_refit/BUDGET.json)

```json
{"plan": "count-refit", "approved": "<your words>", "expires": "2026-12-06",
 "limits": {"max_cpus_held": 200, "max_gpus_held": 5, "cpu_hours": 6000, "gpu_hours": 360,
            "max_job_mem_gb": 192, "max_job_time_h": 72, "max_jobs": 3000},
 "warn_fraction": 0.8, "max_fail_fraction": 0.2, "timeout_expected": true, "time_floor_h": 4}
```

- **GPU-hours:** 239 estimated, times 1.5, gives 360.
- **CPU-hours:** about 2,250 for the CPUs that sit with the GPU jobs, 1,500 for scoring and 250 for the CPU tools, about 4,000 in total. Times 1.5 gives 6,000.
- **Jobs:** 3,000 covers the scoring array tasks and the reruns.

## Checks before the large submission

- Run the tests on the new commit and do a dry run of every job.
- Check prepped file fingerprints in each job.
- Check memory and GPU use per batch; report each batch in five lines.

## Timeline after approval

- Fits: about 2-3 days, including queue.
- Scoring: finishes about half a day after the last fit.
- Figure, number and text refresh: about 1 day.
- Total: about 3.5-4 days.
