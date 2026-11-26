# Pass 46 ledger notes

- Retirements: 260 replaced, 93 not-live, 104 removed, and 238 known-stale; 695 rows total.
- The new ledger has 266 rows. Of these, 260 link to failing old claims and six check the current per-penalty task-count sentence.
- The median standard-error input for Supplementary Note 11 keeps its existing selector and full precision; it has no direct printed anchor.
- `P41_066` and `P41_069` are removed with the deleted repeated sentence. `P41_067`, `P41_068`, `P41_070` and `P41_071` pass on the pre-wording-fix text, so they are not retired; current rows supersede their old anchors.
- The unmodified checkout at `a4ebd57` has 461 failures before this change. Rechecking its live text from `2c113a2` gives the stated 457; the four extra failures are the anchor-only rows `P41_067`, `P41_068`, `P41_070` and `P41_071` after the repeated sentence was removed.
- Known-stale rows are the rows in Note 10 and Tables S10-S11, plus rows whose ledger note identifies the same replication material. Each uses the required stale reason.
- Text conflicts: none found. Unclassified rows: none.

## Unledgered rule (b) numbers
- The Limitations phrase “no task” maps to the empty `unc_scvi_above_tasks` list in `paper/refit_refresh/text_numbers_b.json` (count 0), but the checker requires `written` to occur literally in the paragraph; it cannot match numeric `0` to “no”.
- The prior tuned strengths 10 (MMD) and 0.3 (Sinkhorn) are not recorded by the rule (b) sources; `paper/figure_data_ruleb/table1_tuned.csv` records only the new strengths 300 and 100. Rule (a) sources are prohibited for these rows.
