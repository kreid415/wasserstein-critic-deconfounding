# Tuned-strength replication: run list, predictions and readout rule

## What this folder is for

The paper picks each penalty's strength on training seeds 100-102: the **tuned strength** is the grid strength with the best
mean selection score. Picking the best of several noisy strengths flatters the winner, so some of the tuned gain over
conditioned scVI may be luck. This folder sets up the test: refit every penalty at its tuned strength on **new seeds 0-4**,
together with conditioned scVI on the same seeds, and measure how much of the gain survives.

This folder holds the run list, the predictions and the analysis scripts. It makes no fits, scores or cluster jobs. The
analysis rule (`readout.py`) is committed before any new score exists.

## Terms

| Term | Meaning |
|---|---|
| penalty / arm | One of six ways of removing batch effects from the latent space: `discriminator`, `reference`, `pooled`, `barycenter`, `mmd`, `sinkhorn`. Arm `none` is conditioned scVI (no penalty). |
| strength (`lam`) | How heavily the penalty is weighted in the training loss. `none` has strength 0. |
| task | One dataset: `pancreas`, `lung`, `immune`, `immune_hum_mou` (RNA), `atac_large`, `atac_small` (ATAC gene-activity), `sim1`, `sim2` (simulations). |
| cell | One (task, arm) pair: 8 tasks x 6 penalties = 48 cells (36 on real data, 12 simulated). |
| batch score B | Mean of five batch-mixing metrics: ASW_label/batch, PCR_batch, graph_conn, kBET, iLISI. |
| biology score C | Mean of the finite values among eight biology-conservation metrics (NMI, ARI, ASW_label, isolated-label F1 and silhouette, cLISI, cell-cycle conservation, trajectory). A metric may be absent or NaN for a task. |
| selection score S | 0.4 x B + 0.6 x C. |
| gain | S of a cell minus S of conditioned scVI on the same task. `gain_tuning` is the gain on seeds 100-102 at the tuned strength; `gain_new` is the same on seeds 0-4. |
| shrinkage | `gain_new` - `gain_tuning`. Negative means the tuned gain did not fully survive. |
| tag | The unique name of one fit (`<experiment>_<task>_<arm>_l<strength>_c1_s<seed>_<hash>`). |
| latent | The 10-dimensional cell embedding a fit produces; scores are computed from it. |

## Files

| File | Content |
|---|---|
| `manifest_new.tsv` | 240 new fits, same columns as `manifests/count_refit.tsv`, all conditioned (`cond` 1), seeds 0-4. 140 RNA rows (experiment `CR`: the count-refit row at seed 100 and the tuned strength, only the seed changed; 4 tasks x (6 penalties + `none`) x 5 seeds) and 100 ATAC/simulation rows (experiment `X1`: 20 penalty settings x 5 seeds). Per task: pancreas, lung, immune, immune_hum_mou 35 each; atac_large, atac_small 20 each; sim1, sim2 30 each. |
| `reused.tsv` | 40 earlier replication fits that already sit at the tuned strength with all five seeds and the same inputs as the seed-100 sweep row: 4 penalty settings (atac_large barycenter 1 and discriminator 0.3; atac_small barycenter 3 and mmd 10; 20 fits) and conditioned scVI on atac_large, atac_small, sim1, sim2 (20 fits). `source` names the earlier manifest holding the tag. |
| `fits_all.tsv` | All 280 fits the readout uses (`origin` = `new` or `reused`). |
| `predictions.csv` | 48 rows: tuned strength `lam`, `gain_tuning` and `S_tuning` of each (task, penalty). Real tasks: `best_lam`, `best_S_minus_plain_scvi`, `best_S` of `transfer_strength.csv`. Simulations: `setting`, `S_minus_scvi`, `S` of `simulation_tuned.csv`. |
| `tags/R1.tags`, `R2.tags` | The 140 RNA tags split into two cluster jobs (65 and 75 fits, whole (task, arm) blocks). Lane minutes from `experiments/count_refit/fit_minutes.csv` (method x task): R1 3,325, R2 3,350 (0.75% apart; limit 10%). |
| `tags/R3.tags` | All new atac_large and sim2 rows (50). |
| `tags/W1.tags` | All new atac_small and sim1 rows (50). |
| `tags/T.tags` | Seed 0 of every immune_hum_mou arm (7) and of every new atac_large arm (4): 11 fits. |
| `tags/T_local.tags` | Seed 0 of every new atac_small arm: 4 fits. |
| `build_manifest.py`, `build.sh` | Build everything above. |
| `readout.py` | The analysis rule (below). |
| `latent_check.py` | Flags degenerate latents. |

`predictions.csv` is added to git with `git add -f` because `.gitignore` ignores `*.csv`.

## Commands (repo root, scvi-api Python)

```
bash experiments/count_refit_replication/build.sh [OUT_DIR]          # rewrites the files above; byte-identical on re-run
pytest tests/analysis/test_count_refit_replication.py                # tests (the build test also compares with the committed files)
python scripts/check_tests.py --base count-refit --src experiments/count_refit_replication -- tests/analysis/test_count_refit_replication.py

# after scoring: one DIR/<tag>.csv per fit holding one row of metric columns
python experiments/count_refit_replication/readout.py --fits experiments/count_refit_replication/fits_all.tsv \
    --scores SCORE_DIR [SCORE_DIR ...] --predictions experiments/count_refit_replication/predictions.csv \
    --out OUT [--boot 10000] [--seed 0] [--allow-missing FILE]

# degenerate-latent check: one DIR/<tag>.npz per fit with the latent under key z
python experiments/count_refit_replication/latent_check.py --fits experiments/count_refit_replication/fits_all.tsv \
    --latents LATENT_DIR [LATENT_DIR ...] --out latent_check.csv
```

## Readout rule

- The score file of a tag is the first `DIR/<tag>.csv` found in the `--scores` directories. All five batch metrics must be
  finite; at least one biology metric must be finite. Otherwise the script stops and names the tag.
- A missing score file also stops the script, unless the tag is listed in the `--allow-missing` file; the cell then uses the
  seeds it has (`n_seeds` shows how many).
- `OUT/readout_cells.csv`: per cell `S_new_mean` (mean S over its fits), `S_plain_new_mean` (mean S of the task's `none`
  fits), `gain_new`, `shrinkage`, `above_scvi_new` (`gain_new` > 0).
- `OUT/readout_summary.json`:
  - `primary_mean_shrinkage`: mean shrinkage over the 36 real cells.
  - `ci95`: 95% percentile bootstrap interval of that mean. Each replicate resamples, with replacement, the fits within every
    (task, arm) group and every task's `none` group (`numpy.random.default_rng(seed)`, `--boot` replicates).
  - `n_real_cells`, `n_real_above_scvi_new`, `n_real_above_scvi_tuning` (`gain_tuning` > 0), `sim_mean_shrinkage`.
  - `tau_b_by_task`: Kendall's tau-b between the tuning-seed and new-seed rankings of the six penalties, per task.
  - `boot`, `seed`, and the `sha256` of every input file.
- `latent_check.py` writes `tag, n_cells, n_distinct, degenerate`: a latent is degenerate when it has fewer than 1% distinct
  rows (exact equality), i.e. the embedding collapsed.

## Input commits (read from git objects, nothing outside the repository)

| Input | Commit | Files |
|---|---|---|
| Tuned strengths, earlier replication scores | `a21389f` (`local/refit-refresh`) | `paper/figure_data/transfer_strength.csv`, `simulation_tuned.csv`, `replication_metric_scores.csv` |
| Sweep design of record (A1 rows, seed 100), earlier replication runs | `a475ea3` (`local/sweep-replication`) | `manifests/paper_manifest_stock_pilot_u5_b10_v3.tsv`, `.pilot5.tsv`, `manifests/sweep_replication_x1.tsv`, `sweep_replication_ext1.tsv` |
| X1 design manifest | `2168d75`, sha256 `034403eb206f77296bc857e5776a84e22e6a172f787913875a9ddc159e1fa6c8` | `manifests/paper_manifest_stock_pilot_u5_b10_v3.x1_sinkhorn_redo.tsv` |
| Refit run list, fit minutes | this branch (from `count-refit` c1a197e) | `manifests/count_refit.tsv`, `experiments/count_refit/fit_minutes.csv` |
| Run code | `10a1ca5` | `scripts/prereg_rules.py` here is identical to it |

ATAC and simulation rows are the committed X1 rows at the tuned strength when they exist, and otherwise are built with
`prereg_rules.extension_rows` on the X1 design manifest, as `experiments/sweep_replication/extension_rows.py` did on
`local/sweep-replication`. The build stops if any such row differs from the seed-100 A1 sweep row in a column other than tag,
experiment and seed, or if any new tag was already used by a fitted run.
