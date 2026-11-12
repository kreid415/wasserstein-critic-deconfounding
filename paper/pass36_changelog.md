# Pass 36 (2026-11-12): two new sentences say where the gain over batch-conditioned plain scVI comes from

Base commit d55b524 (branch manuscript-bmc). Commit 0b00ea4 changed the text; this pass adds the script, test, ledger rows and
documents for it. The wording of `paper/manuscript/main.tex` and of every other text was not changed.

## 1. What changed in the text (commit 0b00ea4, `paper/manuscript/main.tex`)

Abstract, Results part, one sentence replaced:
- Old: "At a strength chosen on other tasks, whether a penalty improved on batch-conditioned plain scVI depended on the task, not the penalty: all six scored higher on three of six real tasks and lower on one (median difference $+0.006$)."
- New: "At a strength chosen on other tasks, the penalties almost always removed more batch signal than batch-conditioned plain scVI. Whether this raised the combined score depended on how much biology each task lost, not on the penalty: all six scored higher on three of six real tasks and lower on one (median difference $+0.006$)."
- No new number. Its existing ledger rows P34_N15 to P34_N17 (anchored at "all six scored higher on three of six real tasks" and "and lower on one") still pass.

Results, last subsection ("Gain over batch-conditioned scVI depends on the task"), two sentences added after "...on immune and the large chromatin-accessibility task.":
- "The two parts of the selection score show where this pattern comes from: the penalties raised the batch score above plain scVI's in 33 of the 36 combinations of task and penalty, all three exceptions on pancreas, but raised the biology score in only 14 (Figure 5)."
- "The selection score therefore rose where the extra batch removal cost little biology, as on immune and the large chromatin-accessibility task, and fell where it cost more, as on the human--mouse immune task."

## 2. Where each number comes from

Script `paper/tools/placement_components.py` writes `paper/figure_data/placement_components.json` from two copies of the sweep-analysis
tables: `paper/figure_data/transfer_strength.csv` (rows with `cond == 1`, the six penalties, the six real tasks: 36 rows; `B` = batch
score, `C` = biology score, seed means at the transferred strength) and `paper/figure_data/curves.csv` (plain scVI: rows with
`lam == 0`, `cond == 1`; the file has one such row for each of the six penalty arms of a task, and the script checks that the six
rows of a task hold the same `B` and `C` before using one). "Raised" means strictly greater. The script stops unless
0.4 x (B difference) + 0.6 x (C difference) equals `S_minus_plain_scvi` to within 1e-12 for all 36 rows.

| Number in the text | JSON key | Value computed |
|---|---|---|
| 36 combinations | `n_combinations` | 36 |
| 33 with a higher batch score | `n_batch_higher` | 33 |
| three exceptions | `n_batch_not_higher` | 3 |
| exceptions on pancreas only | `tasks_batch_not_higher`, `n_tasks_batch_not_higher`, `n_batch_not_higher_on_pancreas` | ["pancreas"], 1 task, 3 of the 3 |
| 14 with a higher biology score | `n_bio_higher` | 14 |
| (not in the text) both scores higher | `n_both_higher` | 12 |

All values agree with the text; no deviation. Smallest and largest differences from plain scVI per task (`per_task` in the JSON,
rounded to 3 decimals; the smallest pancreas batch difference is $-0.006$, the only negative batch differences are on pancreas):

| Task | Batch score, min to max | Biology score, min to max |
|---|---|---|
| pancreas | -0.006 to 0.025 | 0.000 to 0.013 |
| lung | 0.007 to 0.032 | -0.012 to 0.002 |
| immune | 0.011 to 0.046 | -0.001 to 0.049 |
| immune_hum_mou | 0.014 to 0.047 | -0.066 to -0.013 |
| atac_small | 0.001 to 0.087 | -0.056 to -0.021 |
| atac_large | 0.028 to 0.125 | -0.018 to 0.016 |

The second added sentence is read against these ranges: the biology difference is small or positive on immune and the large
chromatin-accessibility task and negative throughout on the human--mouse immune task. It has no number of its own and no ledger row.

## 3. Files

Added: `paper/tools/placement_components.py`, `paper/tools/test_placement_components.py` (one test: the JSON written by the script's
`main()` to a temporary path equals the committed JSON, the counts are consistent, and a shifted `S_minus_plain_scvi` column makes
the script stop), `paper/figure_data/placement_components.json`, `paper/pass36_numbers.csv` (8 rows), this file.
Changed: `paper/tools/check_ledger.py` (`LEDGERS` lists `paper/pass36_numbers.csv` before `paper/manuscript_numbers.csv`),
`paper/REPRODUCE.md` (command of the script), `paper/figure_data/MANIFEST.sha256` and `paper/MANIFEST.sha256` (new lines for the
JSON and the ledger), `paper/manuscript/CHANGES.md` (Pass 36 entry), `paper/manuscript_numbers.csv` (rewritten by
`make_manuscript_ledger.py`; the file came out unchanged).

## 4. Ledger rows (`paper/pass36_numbers.csv`)

| Id | Anchor in `main.tex` | Written | Source |
|---|---|---|---|
| P36_01 | in 33 of the 36 | 33 | JSON `n_batch_higher` |
| P36_02 | in 33 of the 36 | 36 | JSON `n_combinations` |
| P36_03 | all three exceptions on pancreas | three | JSON `n_batch_not_higher` |
| P36_04 | all three exceptions on pancreas | pancreas | JSON `tasks_batch_not_higher.0` |
| P36_04a, P36_04b | (none) | 1, 3 | JSON `n_tasks_batch_not_higher`, `n_batch_not_higher_on_pancreas` |
| P36_05 | all three exceptions on pancreas | pancreas | expression: one distinct task, all three exceptions on it, and it is pancreas |
| P36_06 | raised the biology score in only 14 | 14 | JSON `n_bio_higher` |

## 5. Checks run and results

| Check | Result |
|---|---|
| `python paper/tools/placement_components.py` | writes the JSON; 36, 33, 3, 14, 12 as above; rerun gives the same SHA-256 |
| `python paper/tools/check_ledger.py` | `paper/pass36_numbers.csv: 8 values re-read, 0 failures`; `ledger check: OK` (P34_N15 to P34_N17 pass) |
| `python paper/tools/make_manuscript_ledger.py` | run; `paper/manuscript_numbers.csv` unchanged |
| `python paper/manuscript/check_conversion.py` | `conversion checks: OK (0 problems)`; 33, 36 and 14 listed as new numbers of the last Results paragraph |
| `python paper/tools/abstract_words.py --tex paper/manuscript/main.tex` | 304 words (limit 350) |
| `python -m pytest -q -p no:cacheprovider paper/tools` | 146 passed |
| `python scripts/check_tests.py --base d55b524 --src paper/tools -- paper/tools` | `check_tests: OK`, no WARN (the first version of the script left its output lines untested; `main()` was added and the test calls it) |
| `python paper/manuscript/build.py` | `build: OK (0 problems, 9 notes)`; main.pdf 34 pages, supplement.pdf 27 pages |
