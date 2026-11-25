# Count-only refit score value check

Quality control (QC) merged and paired 1915 refit score rows with original fits. The batch composite is the mean of five batch-removal metrics and is missing if any component is missing. The biology composite is the mean of eight biology-conservation metrics, ignoring missing components. Spearman correlation compares seed-mean refit and original scores across configurations. Interquartile range (IQR) spans the 25th to 75th percentiles.

Flag counts (each count is a flag row): out_of_range: 0 nan_pattern: 868 seed_outlier: 0 large_shift: 133. Missingness differences by metric: isolated_label_F1: 434; isolated_label_silhouette: 434. Diagnostic counts are numbers of fits per experiment and task.

Short paired summary, pooled across methods within each task; Spearman correlations use seed-mean configurations:

| experiment/task | n | d_batch median [IQR] | d_bio median [IQR] | batch Spearman | bio Spearman |
| --- | --- | --- | --- | --- | --- |
| CP/atac_large_peaks | 85 | -0.085 [0.071] | 0.257 [0.055] | 0.73 | 0.56 |
| CP/atac_small_peaks | 85 | -0.088 [0.075] | 0.143 [0.068] | 0.98 | 0.82 |
| CR/immune | 443 | 0.012 [0.030] | -0.001 [0.034] | 0.97 | 0.83 |
| CR/immune_hum_mou | 434 | 0.010 [0.018] | -0.001 [0.026] | 0.94 | 0.87 |
| CR/lung | 434 | 0.126 [0.105] | -0.026 [0.068] | 0.91 | 0.59 |
| CR/pancreas | 434 | 0.014 [0.021] | 0.010 [0.029] | 0.98 | 0.92 |

Diagnostic counts (fits; skipped labels, forced-one labels, trajectory-root fallback):

| experiment | task | kbet_labels_skipped_gt0 | kbet_labels_forced_one_gt0 | traj_root_fallback_true |
| --- | --- | --- | --- | --- |
| CP | atac_large_peaks | 0 | 0 | 0 |
| CP | atac_small_peaks | 85 | 0 | 0 |
| CR | immune | 0 | 4 | 0 |
| CR | immune_hum_mou | 434 | 421 | 0 |
| CR | lung | 0 | 8 | 0 |
| CR | pancreas | 434 | 266 | 0 |

Ten largest absolute paired differences in each composite:

| rank | largest biology difference (tag, value) | largest batch difference (tag, value) |
| --- | --- | --- |
| 1 | CR_lung_barycenter_l1000_c1_s101_4f603909, -0.414 | CR_immune_barycenter_l3000_c0_s102_5138dea1, 0.311 |
| 2 | CP_atac_large_peaks_discriminator_l1_c1_s101_0e111a46, 0.384 | CP_atac_small_peaks_sysvi_l50_c1_s0_58167695, -0.270 |
| 3 | CP_atac_large_peaks_pooled_l3_c1_s101_1e7b7040, 0.357 | CR_lung_reference_l10_c0_s102_5799b742, 0.255 |
| 4 | CP_atac_large_peaks_sysvi_l1_c1_s0_a5a2684b, 0.337 | CR_lung_reference_l10_c0_s101_8da95728, 0.250 |
| 5 | CP_atac_large_peaks_discriminator_l1_c1_s100_b0dfad6c, 0.329 | CR_lung_discriminator_l1000_c1_s100_065fd32f, 0.250 |
| 6 | CP_atac_large_peaks_sinkhorn_l300_c1_s101_6ce8067e, 0.327 | CR_lung_reference_l10_c0_s100_d3c99563, 0.250 |
| 7 | CP_atac_large_peaks_mmd_l3000_c1_s102_bd4656d7, 0.323 | CR_lung_pooled_l10_c0_s101_9859a751, 0.247 |
| 8 | CP_atac_large_peaks_reference_l3_c1_s100_ab9bc4bd, 0.323 | CP_atac_small_peaks_sysvi_l1_c1_s0_a7a67a62, -0.247 |
| 9 | CP_atac_large_peaks_sinkhorn_l300_c1_s102_244e4683, 0.321 | CP_atac_small_peaks_sysvi_l1_c1_s1_3bc74150, -0.245 |
| 10 | CP_atac_large_peaks_discriminator_l1_c1_s102_cdbd90cd, 0.321 | CR_lung_pooled_l10_c0_s100_e6175fb0, 0.241 |

Input Secure Hash Algorithm 256-bit (SHA-256) digests:

manifest_gpu.tsv: 8a5f9c48e57c85065f7573149d3590e7f11b0405d38f5b706a492f223e176104
manifest_cpu.tsv: 11870ce3165307b2dfddbf07578d2f58acd93b52022793427f54c93e651c3603
metric_scores.csv: 8dd606bcd9e8f65ede4ac769a51c6f7555113c1ad320e831e49ed05f6ab2e007
scores_files.sha256: 6b1537c77362e10cc0a1f65cca3aced11289bfe6fe030c68e8f22dcd9e46b34f
count_refit_scores_20261125.tgz: e2df7b09cf2c6d69f5cd0058bbf0a8511c95e7b51e506e86ebaad30b551de456
env_count-refit-qc.yml: 1f2bc1d57cbf5dd480a95b6c208db6cf20df70870206c25a39eab38faeb85fa4

Command: `/home/kendall/miniconda3/envs/count-refit-qc/bin/python experiments/count_refit_qc/qc_scores.py --inputs /home/kendall/cs_work_mofatest/count_refit_qc_20261125/inputs --out experiments/count_refit_qc/results`

Python: `/home/kendall/miniconda3/envs/count-refit-qc/bin/python`
