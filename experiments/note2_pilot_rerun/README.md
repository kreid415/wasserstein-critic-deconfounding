# Supplementary Note 2 pilots refitted on count-only data: run list, strength windows, job tag lists

## What this folder is for

Supplementary Note 2 reports two pilots that were fitted on the input files as distributed by the single-cell integration
benchmark (scIB). The main results now use the count-only files (`<task>__valid.h5ad`). `RUN_PLAN.md` (approved 2026-12-03)
refits both pilots on the count-only files. This folder builds the list of fits to run (276 pilot fits plus 3 extension fits),
the job tag lists and the record of how the penalty strengths were chosen. It makes no fits, scores or cluster jobs.

## Terms

| Term | Meaning |
|---|---|
| penalty / arm | One way of removing batch effects from the latent space: `discriminator`, `reference`, `pooled`, `barycenter`, `mmd` (maximum mean discrepancy), `sinkhorn`. Arm `none` is scVI without a penalty. |
| strength (`lam`) | How heavily the penalty is weighted in the training loss. |
| decoder (`cond`) | `cond` 1: the decoder also receives the batch label (conditioned). `cond` 0: it does not (unconditioned). |
| count-only sweep | Experiment `CR` of `manifests/count_refit.tsv`: every penalty, strength and decoder on the count-only files, seeds 100-102. Its scores are in the data folder D. |
| template row | The `CR` row a new row is copied from. A new row differs from it only in `tag`, `experiment` and `adv_input` / `zstd`. |
| `adv_input` | What the adversary (the penalty) sees: the posterior `mean` of the latent, or a posterior `sample`. |
| `zstd` | 1: each latent dimension is standardised before the adversary sees it; 0: not. |
| batch score B | Mean of five batch-mixing metrics (ASW_label/batch, PCR_batch, graph_conn, kBET, iLISI). |
| rule R4 | The pre-registered rule that picks the "matched" strength: the strength whose batch score B is nearest the target b* = b0 + 0.5 (b_common - b0), where b0 is B of scVI without penalty and b_common is the lowest, over the six penalties, of each penalty's best B. The window is the matched strength and its two grid neighbours (`lo`, `hi`). |
| edge | A matched strength with no grid neighbour on one side. R4 then asks for one more grid point (an extension), at most 2 per side. |
| lane minutes | Measured fit minutes of one fit (`experiments/count_refit/fit_minutes.csv`, method x task); a job runs 8 fits at once ("lanes"). |

## Experiment codes (new; none is used in any manifest of the repository)

| Code | Pilot | Rows |
|---|---|---|
| `N2S` | Posterior sample (`adv_input=sample`, `zstd=0`): immune; discriminator, reference, pooled; both decoders; window of 3 strengths; seeds 100-102 | 54 |
| `N2Z` | Standardised input (`adv_input=mean`, `zstd=1`): immune; discriminator, reference, pooled, mmd, sinkhorn; both decoders; same windows | 90 |
| `N2L` | Standardised latent (`adv_input=mean`, `zstd=1`, `cond` 1): pancreas and immune; mmd and sinkhorn at every strength of the count-only grid (10 and 12 strengths); seeds 100-102 | 132 |
| `N2E` | Extension fits of the default setting (`mean`, `zstd=0`) that rule R4 asks for | 3 |

Tags come from `build_count_refit_manifest.tag` (the function that made the `CR` tags). The build stops if a tag repeats or equals
a tag in any tab-separated file of the repository that has a `tag` column (`manifests/`, `experiments/`, `scripts/`, `legacy/`, `docs/`).

## Files

| File | Content |
|---|---|
| `manifest.tsv` | 279 rows, same columns and header style as `manifests/count_refit.tsv`. |
| `window_record.json` | Rule R4 result per cell (`task|cond|arm`): `b0`, `b_common`, `bstar`, `matched`, `lo`, `hi`, `flags`, `provisional`, which pilots use it; the extensions; the R1 base grids; path and sha256 of every input (manifest, failures table, R1 record, 387 score files); repository files are listed by repo-relative path, so the file is the same in every copy of the repository. |
| `tags/T.tags` | Quick test job (14 fits): seed 100, one conditioned-decoder row at the matched strength per (pilot, method) on immune (3 + 5 + 2 = 10), standardised Sinkhorn on pancreas at strength 30000 (the setting that collapsed before), and all 3 extension fits. |
| `tags/P1.tags` ... `P4.tags` | The 276 pilot rows split in four disjoint lists (72, 72, 71, 61 fits). Lane minutes 3254, 3254, 3241, 3247 (0.4% apart; limit 10%; total 12,996 = the plan's table). Rows are assigned one at a time, longest first, to the lightest list. Every row of a cell with a provisional window (18 rows) is in P4, which is submitted last. |
| `build_manifest.py`, `build.sh` | Build everything above. |
| `RUN_PLAN.md`, `BUDGET.json` | The approved plan and budget. |

`cluster/jhpce/prod_command.py` has the jobs `n2pT` (T) and `n2p1`-`n2p4` (P1-P4): stage `note2_pilot_rerun`, this manifest,
tasks `immune pancreas`; experiments `N2S N2Z N2L` (`n2pT` also `N2E`). The job script refuses a job whose declared experiments and
tasks differ from what its tags span, so these declarations equal the spans of the tag files (a test checks it). Every job header now
has `#SBATCH --exclude=compute-172` (that node stalled a job for 16 h).

## Commands (repo root, scvi-api Python)

```
python experiments/note2_pilot_rerun/build_manifest.py [OUT_DIR] [--data-dir D]   # same as: bash experiments/note2_pilot_rerun/build.sh
pytest tests/analysis/test_note2_pilot_rerun.py                                   # tests; the build test compares with the committed files
python scripts/check_tests.py --base count-refit --src experiments/note2_pilot_rerun cluster/jhpce -- tests/analysis/test_note2_pilot_rerun.py
```

`OUT_DIR` defaults to this folder; the output is byte-identical on re-run. D defaults to
`/home/kendall/experiment_data/wasserstein-critic-deconfounding` (inputs `count_refit/scores/<tag>.csv`, `count_refit/failures.csv`; the
score files are read with the `csv` module because the pandas C parser crashed on their quoted JSON column).

## Strength window

Rule R4 (`scripts/prereg_rules.py` `r4_stage`; driver `scripts/freeze_matched_lambda.py --stage a1`) is applied unchanged: immune,
seeds 100-102, both decoders, scVI `none` plus all six penalties (barycenter included, so it enters b_common). The rule reads
experiment code `A1`, so the `CR` rows are relabelled `A1` in memory; nothing else differs. All 387 rows were scored; `failures.csv`
is empty. Only the 10 cells (5 methods x 2 decoders) whose strengths the pilot rows use may ask for an extension.

**R1 base grids (choice).** R4 needs, per method family and decoder, the grid that rule R1 froze, to count how many extension rounds a
cell has used. The count-only sweep copies the original A1 rows, so the committed `docs/prereg/r1_record.json` (`a1_grid`) is used as it
is. The build checks that every count-only strength lies on that grid or within the rule's 2 extension steps beyond its edge (it stops
otherwise). The sweep lacks 10000 and 30000 for Sinkhorn with the unconditioned decoder, which the base grid has; this changes no window
because that cell's matched strength (30) is far from an edge.

| Method | Unconditioned decoder (`cond` 0): lo / matched / hi | Conditioned decoder (`cond` 1): lo / matched / hi |
|---|---|---|
| discriminator | 0.03 / 0.1 / 0.3 | 30 / 100 / 300 |
| reference | 1000 / 3000 / **10000** (provisional) | 0.03 / 0.1 / 0.3 |
| pooled | 0.3 / 1 / 3 | 0.1 / 0.3 / 1 |
| mmd | 10 / 30 / 100 | 3 / 10 / 30 |
| sinkhorn | 10 / 30 / 100 | 1 / 3 / 10 |

(barycenter, not used by the pilots: 3 / 10 / 30 and 0.1 / 0.3 / 1.) Targets b*: unconditioned 0.5350, conditioned 0.6616 (b0 0.4639 and 0.6472).

## Extension status: needed, not yet fitted

For the reference critic with the unconditioned decoder the matched strength is 3000, the top of its grid, so rule R4 asks for one
more point at **10000**. The 3 extension fits (`N2E`, seeds 100-102; template = the `CR` row at 3000 with only the strength changed) are
in `manifest.tsv` and in `T.tags`. Until they are fitted and scored, the window of that cell is provisional: 1000 / 3000 / 10000
(edge strength, its inner neighbour, extension strength). All its pilot rows (`N2S` and `N2Z`, 18 fits) are in P4, so they can be held
back. After the extension is scored, rule R4 must be re-run with the `N2E` rows added to the sweep as `A1`; this builder does not do
that yet. If the matched strength then moves, the affected pilot rows and P4 are rebuilt.
