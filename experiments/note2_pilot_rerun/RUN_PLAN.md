# Run plan: Supplementary Note 2 pilots rerun on count-only data

Status: **awaiting user approval** (new GPU work). Budget file: `BUDGET.json` (field `approved` is empty until the user answers).
Written 2026-12-03 for to-do item 7 ("RERUN both Note 2 pilots on count-only data"), decision file todo_decisions.md.

## Goal

The paper's tasks now use count-only input files. Supplementary Note 2 still reports two pilots fitted on the files as distributed by the
single-cell integration benchmark (scIB). This plan refits both pilots on the count-only files, so Note 2 describes the same data as the
main results. The ATAC (chromatin accessibility) half of the input pilots is unaffected by the count-only change and is not refitted.

## What is run

All fits: scVI backbone of record (10 latent dimensions, 1 hidden layer of 128 units, ZINB likelihood, minibatch 128, 90% training split),
count-only files (`<task>__valid.h5ad`), seeds 100-102, code and runner of the count-only refit (`manifests/count_refit.tsv` rows are the
template: only the adversary input (`adv_input`) or standardisation (`zstd`) column changes).

| Part | Pilot | Task | Methods | Decoder | Strengths | Fits |
|---|---|---|---|---|---|---|
| a1 | Posterior sample instead of posterior mean (`adv_input=sample`) | immune | JS discriminator, reference critic, pooled critic | both (conditioned, unconditioned) | 3-point window per (method, decoder) | 54 |
| a2 | Standardised instead of unstandardised posterior means (`zstd=1`) | immune | JS discriminator, reference, pooled, MMD, Sinkhorn | both | 3-point window | 90 |
| b | Standardised-latent pilot (`zstd=1`) | pancreas, immune | MMD (10 strengths), Sinkhorn (12 strengths) | conditioned | full count-refit grid | 132 |
| | | | | | **Total** | **276** |

**Strength window for a1/a2.** Originally the three strengths (`a1_matched_lo`, `a1_matched`, `a1_matched_hi`) were set by the pre-registered
rule R4 (`scripts/freeze_matched_lambda.py --stage a1`: the failure-free grid point whose batch score is nearest the target b*, and its two
grid neighbours) applied to the original sweep. The rerun applies the same rule, unchanged, to the count-only sweep scores (stage CR, seeds
100-102). The comparison fits (posterior mean, unstandardised) already exist in the count-only sweep at every grid strength, so no
comparison fits are refitted. If the rule needs a grid point beyond the edge (its extension path, at most 2 per edge), those few extra
fits are covered by the budget margin.

**Comparison and decision rules** are unchanged from the original pilots: rules R2 (posterior sample) and R3 (standardised input) with the
recorded constants (`docs/prereg/r2r3_record.json`: ROPE 0.01, collapse threshold 0.10 biology score); for part b the Figure 5a quantity
(each penalty's best batch score across strengths minus conditioned scVI's) with standardised MMD and Sinkhorn substituted for pancreas and
immune, matched to unstandardised counterparts by file, strength and seed, plus the collapse count.

**Option noted, not adopted:** the 18 part-a2 fits for immune, conditioned decoder, MMD and Sinkhorn have the same settings as 18 of the
part-b fits. Reusing them would save about 1 GPU-hour; they are kept separate so each pilot keeps its own fits, as originally run.

## Estimate (from `experiments/count_refit/fit_minutes.csv`, measured count-only fit minutes per method and task on L40S)

```
                     part      task            arm   n  min_per_fit  n_lams            seeds  lane_min
0      a_posterior_sample    immune  discriminator  18         15.0     NaN              NaN     270.0
1      a_posterior_sample    immune      reference  18        128.0     NaN              NaN    2304.0
2      a_posterior_sample    immune         pooled  18         95.0     NaN              NaN    1710.0
3    a_standardized_input    immune  discriminator  18         15.0     NaN              NaN     270.0
4    a_standardized_input    immune      reference  18        128.0     NaN              NaN    2304.0
5    a_standardized_input    immune         pooled  18         95.0     NaN              NaN    1710.0
6    a_standardized_input    immune            mmd  18         17.0     NaN              NaN     306.0
7    a_standardized_input    immune       sinkhorn  18         39.0     NaN              NaN     702.0
8   b_standardized_latent  pancreas            mmd  30         13.0    10.0  [100, 101, 102]     390.0
9   b_standardized_latent  pancreas       sinkhorn  36         31.0    12.0  [100, 101, 102]    1116.0
10  b_standardized_latent    immune            mmd  30         17.0    10.0  [100, 101, 102]     510.0
11  b_standardized_latent    immune       sinkhorn  36         39.0    12.0  [100, 101, 102]    1404.0
```

- Table estimate: 12,996 lane-minutes = **27.1 GPU-hours** at 8 fits per L40S card.
- Check against measurement: the replication jobs R1/R2 (2026-11-28) took 5.44 h and 5.40 h where the same table predicted 6.93 h and 6.98 h
  (ratio 0.78), so the expected use is about 21 GPU-hours. The budget uses the higher table figure.
- Quick test run before production: one fit of each (pilot part, method) on immune (10 fits) plus standardised Sinkhorn on pancreas at strength 30,000
  (the setting that collapsed before): about 1.5 GPU-hours.
- CPU with the GPU jobs: 10 CPUs per job, about 286 CPU-hours. Scoring on `shared` (1 CPU per latent, measured count-only scoring:
  immune 1,578 s at 12 GB, pancreas 464 s at 17 GB): about 101 CPU-hours.

## Jobs (JHPCE, partition `gpu`, account `jhpce`)

| Job | Content | Request | Time limit |
|---|---|---|---|
| quick test | 11 fits: one per (pilot part, method) on immune (3 + 5 + 2) plus standardised Sinkhorn on pancreas at 30,000 | 1 L40S, 10 CPUs, 40 GB | 4 h |
| P1-P4 | 276 fits split into four tag lists balanced by lane-minutes (~3,250 each) | 1 L40S each, 10 CPUs, 40 GB | 14 h (2 x table estimate) |
| scoring | job arrays on `shared`, 1 CPU per latent, at most 30 at once | 1 CPU, 14 GB immune / 17 GB pancreas | 1 h |

- Memory: R1/R2 peaked at 28.6-30.0 GB with 8 fits on immune-sized tasks; 40 GB = peak + 33%.
- All GPU jobs `--exclude=compute-172` (the R3 replication job stalled there for 15.9 h on 2026-11-28) and run under job-watch.
- At most 3 GPU jobs at once (the account's 5-GPU limit is shared with other work).

## Budget (`BUDGET.json`)

GPU-hours 43 (= (27.1 + 1.5) x 1.5); CPU-hours 600 (= (286 + 101) x 1.5, rounded up); at most 3 GPUs and 60 CPUs held; 48 GB and 16 h per job;
400 jobs; expires 2026-12-31.

## Steps after approval (in order)

1. Build the pilot run list (`experiments/note2_pilot_rerun/build_manifest.py`): apply rule R4 to the count-only sweep scores for the
   window, write the 276 rows from the count-refit template rows, check that each row differs from its template only in `adv_input`/`zstd`,
   tag and experiment, and that no tag was used before; tests; commit. (No GPU; done by the default code worker and checked.)
2. Make sure the count-only input files on JHPCE fastscratch are present and fingerprint-checked (the `__valid.h5ad` files were written
   2026-11-18 and fall under the 30-day purge around 2026-12-18; re-stage them first).
3. Quick test job; check time and memory; then P1-P4 under job-watch; scoring as fits land; analysis with the unchanged rules.

## Not covered by this plan

Rewriting Supplementary Note 2 (later Codex text pass), the ATAC half of the input pilots (unchanged data), any change of decision rules.
