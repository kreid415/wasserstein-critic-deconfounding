# Count-only refit score value check

Quality control (QC) merged and paired 1915 refit score rows with original fits. The batch composite is the mean of five batch-removal metrics and is missing if any component is missing. The biology composite is the mean of eight biology-conservation metrics, ignoring missing components. Spearman correlation compares seed-mean refit and original scores across configurations. Interquartile range (IQR) spans the 25th to 75th percentiles.

Flag counts (each count is a flag row): out_of_range: 0 nan_pattern: 868 seed_outlier: 24 large_shift: 133. Missingness differences by metric: isolated_label_F1: 434; isolated_label_silhouette: 434. For lung, all 434 refit fits have missing isolated-label F1 and isolated-label silhouette scores. The count-only lung file retains 4 of 16 batches, and every cell type occurs in all 4, so single-cell integration benchmarking (scIB) finds no isolated label. The biology composite averages 5 metrics in refit fits and 7 metrics in original fits. Lung refit and original differences compare different datasets: 9,701 cells in 4 batches versus 32,472 cells in 16 batches.

Seed outliers (deviation from that configuration's median):

| tag | metric | deviation | threshold |
| --- | --- | ---: | ---: |
| CR_pancreas_barycenter_l1000_c0_s102_d7c873b8 | batch | -0.12513 | 0.1 |
| CR_pancreas_barycenter_l3000_c0_s102_a871dbc2 | batch | -0.10858 | 0.1 |
| CR_lung_barycenter_l1000_c1_s100_72744904 | batch | 0.11703 | 0.1 |
| CR_lung_barycenter_l3000_c1_s100_68bf1364 | batch | 0.10348 | 0.1 |
| CR_lung_barycenter_l300_c0_s100_c72a6464 | batch | 0.11967 | 0.1 |
| CR_lung_reference_l1000_c0_s101_56d8e7c5 | batch | -0.1876 | 0.1 |
| CR_immune_barycenter_l3000_c0_s100_33d3f8c8 | batch | -0.15858 | 0.1 |
| CR_immune_barycenter_l3000_c0_s102_5138dea1 | batch | 0.13267 | 0.1 |
| CR_pancreas_barycenter_l1000_c0_s100_10ab7461 | bio | -0.11418 | 0.1 |
| CR_lung_barycenter_l300_c0_s100_c72a6464 | bio | -0.1346 | 0.1 |
| CR_lung_barycenter_l1000_c1_s101_4f603909 | bio | -0.16437 | 0.1 |
| CR_lung_discriminator_l3_c0_s101_5ac7df3d | bio | -0.11868 | 0.1 |
| CR_lung_discriminator_l10_c0_s101_ed0c94af | bio | 0.11598 | 0.1 |
| CR_lung_barycenter_l300_c1_s102_ad03567b | bio | 0.13756 | 0.1 |
| CR_immune_barycenter_l3000_c0_s100_33d3f8c8 | bio | -0.10873 | 0.1 |
| CR_immune_sinkhorn_l300_c1_s101_5638e038 | bio | 0.11864 | 0.1 |
| CR_immune_barycenter_l300_c1_s102_9545284c | bio | -0.12916 | 0.1 |
| CR_immune_barycenter_l1000_c1_s102_b8681764 | bio | -0.21831 | 0.1 |
| CR_immune_barycenter_l3000_c1_s102_fc85ac48 | bio | 0.11294 | 0.1 |
| CR_immune_barycenter_l3000_c0_s102_5138dea1 | bio | 0.13392 | 0.1 |
| CR_immune_hum_mou_pooled_l1000_c1_s100_84a55e24 | bio | -0.10093 | 0.1 |
| CR_immune_hum_mou_barycenter_l1000_c0_s101_9bb87e05 | bio | 0.10786 | 0.1 |
| CR_immune_hum_mou_barycenter_l3000_c0_s101_28b793a4 | bio | 0.10848 | 0.1 |
| CR_immune_hum_mou_sysvi_l50_c1_s2_f057a4a7 | bio | -0.10761 | 0.1 |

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
