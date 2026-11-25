# Count-only refit score value check

This script validates the 1,915 count-only refit score files, pairs each fit with its original score, computes batch-removal and biology-conservation composites, applies fixed value checks, and writes paired summaries and plots. It checks score tags and design fields against both manifests before calculating results.

## Inputs

Place the supplied files in one directory with `scores/` beneath it:

| Input | SHA-256 |
|---|---|
| `manifest_gpu.tsv` | `8a5f9c48e57c85065f7573149d3590e7f11b0405d38f5b706a492f223e176104` |
| `manifest_cpu.tsv` | `11870ce3165307b2dfddbf07578d2f58acd93b52022793427f54c93e651c3603` |
| `metric_scores.csv` | `8dd606bcd9e8f65ede4ac769a51c6f7555113c1ad320e831e49ed05f6ab2e007` |
| `scores_files.sha256` | `6b1537c77362e10c0a1f65cca3aced11289bfe6fe030c68e8f22dcd9e46b34f` |
| `count_refit_scores_20261125.tgz` | `e2df7b09cf2c6d69f5cd0058bbf0a8511c95e7b51e506e86ebaad30b551de456` |
| `env_count-refit-qc.yml` | `1f2bc1d57cbf5dd480a95b6c208db6cf20df70870206c25a39eab38faeb85fa4` |

## Reproduce

From the repository root, using the captured environment `env_count-refit-qc.yml`:

```bash
/home/kendall/miniconda3/envs/count-refit-qc/bin/python experiments/count_refit_qc/qc_scores.py --inputs /home/kendall/cs_work_mofatest/count_refit_qc_20261125/inputs --out experiments/count_refit_qc/results
```

The script imports the metric lists directly from `scripts/score_scib_native.py`. It uses no randomness. Output hashes are written to `MANIFEST.sha256`.
