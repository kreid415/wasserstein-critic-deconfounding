#!/usr/bin/env python3
"""Validate and compare count-only refit scores with their original fits."""
import argparse
import ast
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

IDENTITY = ["experiment", "task", "arm", "lam", "cond", "seed", "n_latent"]
PAIR = ["task", "arm", "lam", "cond", "seed", "n_latent"]
DIAGNOSTICS = ["kbet_labels_skipped", "kbet_labels_forced_one", "traj_root_fallback"]


def metric_lists(repo):
    tree = ast.parse((repo / "scripts/score_scib_native.py").read_text())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"BATCH_METRICS", "BIO_METRICS"}:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    assert set(found) == {"BATCH_METRICS", "BIO_METRICS"}
    return found["BATCH_METRICS"], found["BIO_METRICS"]


def composite(frame, metrics, name, skip_nan):
    values = frame[metrics].astype(float)
    if skip_nan:
        frame[name] = values.mean(axis=1, skipna=True)
    else:
        frame[name] = values.mean(axis=1, skipna=False)
    return frame


def biology_metric_counts(refit, original, bio_metrics):
    counts = {}
    for frame in (refit, original):
        tasks = frame.assign(_task=frame.task.str.replace(r"_peaks$", "", regex=True))
        for task, group in tasks.groupby("_task"):
            n_finite = np.isfinite(group[bio_metrics].astype(float)).all(axis=0).sum()
            counts.setdefault(task, []).append(int(n_finite))
    return {task: tuple(values) for task, values in counts.items()}


def read_inputs(inputs, batch_metrics, bio_metrics):
    manifests = [pd.read_csv(inputs / name, sep="\t", comment="#")
                 for name in ("manifest_gpu.tsv", "manifest_cpu.tsv")]
    manifest = pd.concat(manifests, ignore_index=True)
    if manifest.tag.duplicated().any():
        raise ValueError("manifest contains duplicate tags")
    files = sorted((inputs / "scores").glob("*.csv"))
    frames = []
    for path in files:
        score = pd.read_csv(path)
        if len(score) != 1:
            raise ValueError(f"{path.name}: expected one score row, found {len(score)}")
        if score.iloc[0]["tag"] != path.stem:
            raise ValueError(f"{path.name}: score tag does not equal file name")
        frames.append(score)
    scores = pd.concat(frames, ignore_index=True)
    if scores.tag.duplicated().any():
        raise ValueError("score files contain duplicate tags")
    if set(scores.tag) != set(manifest.tag):
        raise ValueError(f"score tags differ from manifest: {len(set(manifest.tag)-set(scores.tag))} missing, "
                         f"{len(set(scores.tag)-set(manifest.tag))} extra")
    score_by_tag = scores.set_index("tag")
    manifest_by_tag = manifest.set_index("tag")
    for col in IDENTITY:
        left, right = manifest_by_tag[col].sort_index(), score_by_tag[col].reindex(manifest_by_tag.index).sort_index()
        if col in {"lam", "cond", "seed", "n_latent"}:
            equal = np.isclose(left.astype(float), right.astype(float), rtol=0, atol=1e-12, equal_nan=True)
        else:
            equal = left.fillna("<NA>").astype(str).eq(right.fillna("<NA>").astype(str))
        if not bool(np.asarray(equal).all()):
            raise ValueError(f"score {col} differs from manifest for {int((~np.asarray(equal)).sum())} tags")
    # Manifest values provide design columns; all score-only columns are retained.
    design = manifest.merge(scores.drop(columns=[c for c in IDENTITY if c != "tag"]), on="tag", validate="one_to_one")
    for col in batch_metrics + bio_metrics:
        if col not in design:
            raise ValueError(f"score files are missing metric {col}")
    design = composite(design, batch_metrics, "batch", False)
    design = composite(design, bio_metrics, "bio", True)
    return design


def pair_original(refit, originals, batch_metrics, bio_metrics):
    refit = refit.copy()
    original = originals.copy()
    refit["original_task"] = refit.task.str.replace(r"_peaks$", "", regex=True)
    refit["lam"] = pd.to_numeric(refit.lam).round(6)
    original["lam"] = pd.to_numeric(original.lam).round(6)
    original = composite(original, batch_metrics, "original_batch", False)
    original = composite(original, bio_metrics, "original_bio", True)
    right = original.rename(columns={"task": "original_task", "tag": "original_tag",
                                     "batch": "original_batch", "bio": "original_bio"})
    # Retain only pairing keys and original values; validation catches collisions, including CPU tools.
    original_metric_names = {metric: f"original_{metric}" for metric in batch_metrics + bio_metrics}
    right = right.rename(columns=original_metric_names)
    right = right[["original_task", "arm", "lam", "cond", "seed", "n_latent", "original_tag",
                   "original_batch", "original_bio", *original_metric_names.values()]]
    paired = refit.merge(right, on=["original_task", *PAIR[1:]], how="left", validate="one_to_one", indicator=True)
    if not paired._merge.eq("both").all():
        raise ValueError(f"unmatched original rows: {int((paired._merge != 'both').sum())}")
    paired = paired.drop(columns=["_merge", "original_task"])
    paired["d_batch"] = paired.batch - paired.original_batch
    paired["d_bio"] = paired.bio - paired.original_bio
    return paired


def flag_rows(paired, batch_metrics, bio_metrics):
    flags = []
    metric_cols = batch_metrics + bio_metrics
    for _, row in paired.iterrows():
        record = row.to_dict()
        for metric in metric_cols:
            value = record[metric]
            if pd.notna(value) and (value < -1e-9 or value > 1 + 1e-9):
                flags.append(_flag(record, "out_of_range", metric, value, "[-1e-9, 1+1e-9]"))
            other = record.get("original_" + metric, np.nan)
            if pd.isna(value) != pd.isna(other):
                flags.append(_flag(record, "nan_pattern", metric, value, "same NaN status as original"))
    for metric, value_col, delta_col in (("batch", "batch", "d_batch"), ("bio", "bio", "d_bio")):
        cfg = [c for c in PAIR if c != "seed"]
        for (experiment, task), task_rows in paired.groupby(["experiment", "task"], sort=False):
            medians = task_rows.groupby(cfg, dropna=False)[value_col].transform("median")
            counts = task_rows.groupby(cfg, dropna=False)["seed"].transform("nunique")
            dev = task_rows[value_col] - medians
            eligible = (counts >= 3) & dev.notna()
            scale = 1.4826 * dev.loc[eligible].abs().median() if eligible.any() else np.nan
            threshold = max(0.10, 5 * scale) if pd.notna(scale) else 0.10
            for idx in task_rows.index[eligible & (dev.abs() > threshold)]:
                row = paired.loc[idx].to_dict()
                flags.append(_flag(row, "seed_outlier", metric, row[value_col], threshold, dev.loc[idx]))
    for _, row in paired.iterrows():
        for delta, metric in (("d_batch", "batch"), ("d_bio", "bio")):
            if pd.notna(row[delta]) and abs(row[delta]) > 0.2:
                flags.append(_flag(row.to_dict(), "large_shift", metric, row[delta], 0.2))
    return pd.DataFrame(flags, columns=["tag", "experiment", "task", "arm", "lam", "cond", "seed", "check", "metric", "value", "deviation", "threshold"])


def _flag(row, check, metric, value, threshold, deviation=np.nan):
    return {key: row.get(key, np.nan) for key in ("tag", "experiment", "task", "arm", "lam", "cond", "seed")} | {
        "check": check, "metric": metric, "value": value, "deviation": deviation, "threshold": threshold}


def paired_summary(paired):
    rows = []
    for (experiment, task, arm), group in paired.groupby(["experiment", "task", "arm"], sort=True):
        row = {"experiment": experiment, "task": task, "arm": arm, "n_pairs": len(group)}
        for delta in ("d_batch", "d_bio"):
            vals = group[delta].dropna()
            row[f"{delta}_median"] = vals.median() if len(vals) else np.nan
            row[f"{delta}_iqr"] = vals.quantile(.75) - vals.quantile(.25) if len(vals) else np.nan
        for score in ("batch", "bio"):
            means = group.groupby([c for c in PAIR if c != "seed"], dropna=False)[[score, f"original_{score}"]].mean()
            rho = spearmanr(means[score], means[f"original_{score}"]).statistic if len(means) >= 3 else np.nan
            row[f"{score}_seed_mean_spearman"] = rho
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(paired, out):
    tasks = list(dict.fromkeys(paired.task))
    fig, axes = plt.subplots(2, len(tasks), figsize=(max(8, 3.1 * len(tasks)), 6), squeeze=False)
    for col, task in enumerate(tasks):
        subset = paired[paired.task == task]
        arms = sorted(subset.arm.unique())
        for r, delta in enumerate(("d_batch", "d_bio")):
            ax = axes[r, col]
            for y, arm in enumerate(arms):
                vals = subset.loc[subset.arm == arm, delta].dropna()
                if len(vals):
                    q1, med, q3 = vals.quantile([.25, .5, .75])
                    ax.plot([q1, q3], [y, y], color="C0", linewidth=2)
                    ax.plot(med, y, "o", color="C0", markersize=4)
            ax.axvline(0, color="black", linewidth=.7)
            ax.set_yticks(range(len(arms)), arms)
            ax.invert_yaxis()
            ax.set_title(task if r == 0 else "")
            if col == 0:
                ax.set_ylabel("Batch difference" if r == 0 else "Biology difference")
            ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "qc_paired_delta.png", dpi=300)
    fig.savefig(out / "qc_paired_delta.pdf")
    plt.close(fig)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def markdown_table(frame, floatfmt=".3f"):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        cells = [format(value, floatfmt) if isinstance(value, (float, np.floating)) and pd.notna(value)
                 else "" if pd.isna(value) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out, inputs, paired, flags, summary, command, python, bio_counts):
    counts = flags.check.value_counts().to_dict()
    count_lines = " ".join(f"{name}: {counts.get(name, 0)}" for name in ("out_of_range", "nan_pattern", "seed_outlier", "large_shift"))
    nan_counts = flags.loc[flags.check == "nan_pattern", "metric"].value_counts().sort_index()
    nan_detail = "; ".join(f"{metric}: {count}" for metric, count in nan_counts.items()) or "none"
    seed_flags = flags.loc[flags.check == "seed_outlier"]
    seed_table = ("| tag | metric | deviation | threshold |\n| --- | --- | ---: | ---: |\n" + "\n".join(
        f"| {row.tag} | {row.metric} | {row.deviation:.5g} | {row.threshold:.5g} |"
        for row in seed_flags.itertuples())) if len(seed_flags) else "None."
    short_rows = []
    for (experiment, task), group in paired.groupby(["experiment", "task"], sort=True):
        row = {"experiment/task": f"{experiment}/{task}", "n": len(group)}
        for delta in ("d_batch", "d_bio"):
            values = group[delta].dropna()
            row[f"{delta} median [IQR]"] = (f"{values.median():.3f} [{values.quantile(.75)-values.quantile(.25):.3f}]"
                                              if len(values) else "NA")
        config = [c for c in PAIR if c != "seed"]
        for score in ("batch", "bio"):
            means = group.groupby(config, dropna=False)[[score, f"original_{score}"]].mean()
            rho = spearmanr(means[score], means[f"original_{score}"]).statistic if len(means) >= 3 else np.nan
            row[f"{score} Spearman"] = "NA" if pd.isna(rho) else f"{rho:.2f}"
        short_rows.append(row)
    short = pd.DataFrame(short_rows)
    diag = paired.groupby(["experiment", "task"], sort=True).agg(
        kbet_labels_skipped_gt0=("kbet_labels_skipped", lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum())),
        kbet_labels_forced_one_gt0=("kbet_labels_forced_one", lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum())),
        traj_root_fallback_true=("traj_root_fallback", lambda x: int(x.map(
            lambda value: str(value).lower() in {"true", "1", "1.0"}).sum()))).reset_index()
    top_bio = paired.assign(abs_delta=paired.d_bio.abs()).nlargest(10, "abs_delta")
    top_batch = paired.assign(abs_delta=paired.d_batch.abs()).nlargest(10, "abs_delta")
    largest = ["| rank | largest biology difference (tag, value) | largest batch difference (tag, value) |",
               "| --- | --- | --- |"]
    for rank, (bio_row, batch_row) in enumerate(zip(top_bio.itertuples(), top_batch.itertuples()), 1):
        largest.append(f"| {rank} | {bio_row.tag}, {bio_row.d_bio:.3f} | {batch_row.tag}, {batch_row.d_batch:.3f} |")
    source_files = ["manifest_gpu.tsv", "manifest_cpu.tsv", "metric_scores.csv", "scores_files.sha256", "count_refit_scores_20261125.tgz", "env_count-refit-qc.yml"]
    hashes = [f"{name}: {sha256(inputs / name)}" for name in source_files if (inputs / name).is_file()]
    lung_summary = (f"The biology composite averages {bio_counts['lung'][0]} metrics in refit fits and "
                    f"{bio_counts['lung'][1]} metrics in original fits. " if "lung" in bio_counts else "")
    text = ("# Count-only refit score value check\n\n"
            f"Quality control (QC) merged and paired {len(paired)} refit score rows with original fits. The batch composite is the mean of five batch-removal metrics and is missing if any component is missing. The biology composite is the mean of eight biology-conservation metrics, ignoring missing components. Spearman correlation compares seed-mean refit and original scores across configurations. Interquartile range (IQR) spans the 25th to 75th percentiles.\n\n"
            f"Flag counts (each count is a flag row): {count_lines}. Missingness differences by metric: {nan_detail}. For lung, all 434 refit fits have missing isolated-label F1 and isolated-label silhouette scores. The count-only lung file retains 4 of 16 batches, and every cell type occurs in all 4, so single-cell integration benchmarking (scIB) finds no isolated label. {lung_summary}Lung refit and original differences compare different datasets: 9,701 cells in 4 batches versus 32,472 cells in 16 batches.\n\n"
            "Seed outliers (deviation from that configuration's median):\n\n" + seed_table + "\n\n"
            "Short paired summary, pooled across methods within each task; Spearman correlations use seed-mean configurations:\n\n" + markdown_table(short) +
            "\n\nDiagnostic counts (fits; skipped labels, forced-one labels, trajectory-root fallback):\n\n" + markdown_table(diag) +
            "\n\nTen largest absolute paired differences in each composite:\n\n" + "\n".join(largest) +
            "\n\nInput Secure Hash Algorithm 256-bit (SHA-256) digests:\n\n" + "\n".join(hashes) +
            f"\n\nCommand: `{command}`\n\nPython: `{python}`\n")
    (out / "QC_REPORT.md").write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    batch_metrics, bio_metrics = metric_lists(repo)
    args.out.mkdir(parents=True, exist_ok=True)
    merged = read_inputs(args.inputs, batch_metrics, bio_metrics)
    original = pd.read_csv(args.inputs / "metric_scores.csv")
    paired = pair_original(merged, original, batch_metrics, bio_metrics)
    flags = flag_rows(paired, batch_metrics, bio_metrics)
    summary = paired_summary(paired)
    bio_counts = biology_metric_counts(merged, original, bio_metrics)
    paired.to_csv(args.out / "qc_merged.csv", index=False)
    flags.to_csv(args.out / "qc_flags.csv", index=False)
    summary.to_csv(args.out / "qc_paired_summary.csv", index=False)
    plot_summary(paired, args.out)
    command = f"{Path(__import__('sys').executable)} {Path(__file__).relative_to(repo)} --inputs {args.inputs} --out {args.out}"
    write_report(args.out, args.inputs, paired, flags, summary, command, __import__('sys').executable, bio_counts)
    generated = sorted(p for p in args.out.iterdir() if p.is_file() and p.name != "MANIFEST.sha256")
    (args.out / "MANIFEST.sha256").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in generated))


if __name__ == "__main__":  # pragma: no cover - exercised by CLI invocation
    main()
