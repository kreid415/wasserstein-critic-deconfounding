#!/usr/bin/env python
"""Copies into paper/figure_data the tables of the sweep analysis and of the direct biology check that the paper reads (Pass 35).

Before copying, each source file is checked against the SHA-256 that its folder's own MANIFEST.sha256 records (a mismatch stops the
run before anything is written); the copy's line in paper/figure_data/MANIFEST.sha256 is then written (the old line replaced, or a
line added). Until Pass 35, paper_numbers.json, curves, baseline_points, transfer_strength, single_methods and the biology check were
copied by hand (2026-11-05 and 2026-11-09). Run from the repository root on the workstation (paper-tools Python):
    python paper/figure_scripts/copy_sweep_tables.py
"""
import argparse
import hashlib
import shutil
from pathlib import Path

D = Path("/home/kendall/experiment_data/wasserstein-critic-deconfounding")
SWEEP = D / "sweep_analysis_final_20261112"            # the sweep analysis that every sweep copy comes from (all 448 baseline fits)
BIO = D / "biology_check_20261112_scanorama_l80/run"   # the direct biology check at the first-crossing strengths
OLD = D / "sweep_analysis_final_20261105"              # best-of-k tables only: that analysis left the paper in Pass 23, copies stay from 2026-11-05
PLACEMENT = D / "code/wt_sweep_paper/experiments/sweep_checks/out"   # placement_summary.csv of the same removed analysis
DATA = Path(__file__).resolve().parents[1] / "figure_data"
SWEEP_TABLES = ["curves", "baseline_points", "transfer_strength", "single_methods", "ranking_pairs", "low_signal_pairs",
                "label_transfer_curve", "secondary"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def recorded(manifest):
    """{file name: SHA-256} of a sha256sum manifest."""
    return {name: h for h, name in (ln.split("  ", 1) for ln in Path(manifest).read_text().splitlines() if ln)}


def pin(data, rel):
    """Write the line of data/rel in data/MANIFEST.sha256: the old line is replaced, or the line is added at the end."""
    man = Path(data) / "MANIFEST.sha256"
    lines = man.read_text().splitlines()
    new = f"{sha(Path(data) / rel)}  {rel}"
    hit = [i for i, ln in enumerate(lines) if ln.split("  ", 1)[1] == rel]
    if hit:
        lines[hit[0]] = new
    else:
        lines.append(new)
    man.write_text("\n".join(lines) + "\n")


def copy(src, rel, dest, data=DATA, manifest="source"):
    """Copy src/rel to data/dest and pin it. The source must match its line in `manifest` (default src/MANIFEST.sha256; a path:
    that manifest under the name rel; None: no record to check against)."""
    if manifest is not None:
        manifest = Path(src) / "MANIFEST.sha256" if manifest == "source" else Path(manifest)
        if recorded(manifest).get(rel) != sha(Path(src) / rel):
            raise SystemExit(f"{Path(src) / rel}: differs from its line in {manifest} (nothing copied)")
    out = Path(data) / dest
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(src) / rel, out)
    pin(data, dest)


def copy_run_tables(sweep, data):
    """Refit mode: the sweep tables and paper_numbers.json of one sweep analysis run into `data` (each checked against that run's
    own MANIFEST.sha256 and pinned in data/MANIFEST.sha256). Nothing else is copied: the refit runs have no biology check, no
    placement summary and no first-crossing label transfer (see figure_data/REFIT_STATUS.csv)."""
    Path(data).mkdir(parents=True, exist_ok=True)
    (Path(data) / "MANIFEST.sha256").touch()
    copy(sweep, "paper_numbers.json", "paper_numbers.json", data)
    for f in SWEEP_TABLES + ["best_of_k", "best_of_k_real_mean"]:
        copy(sweep, f"tables/{f}.csv", f"{f}.csv", data)
    copy(sweep, "tables/label_transfer.csv", "label_transfer_nearest_any_crossing.csv", data)


def main(data=DATA):  # pragma: no cover  # the workstation folders; copy and pin are tested
    copy(SWEEP, "paper_numbers.json", "paper_numbers.json", data)
    for f in SWEEP_TABLES:
        copy(SWEEP, f"tables/{f}.csv", f"{f}.csv", data)
    # label_transfer.csv itself is rebuilt at the first crossing (paper/tools/label_transfer_first_crossing.py)
    copy(SWEEP, "tables/label_transfer.csv", "label_transfer_nearest_any_crossing.csv", data)
    for f in ("best_of_k", "best_of_k_real_mean"):
        copy(OLD, f"tables/{f}.csv", f"{f}.csv", data)
    copy(PLACEMENT, "placement_summary.csv", "placement_summary.csv", data, manifest=Path(data) / "MANIFEST.sha256")  # unchanged copy
    copy(BIO, "biology_check.json", "biology_check_first_crossing/biology_check.json", data)
    for p in sorted((BIO / "tables").glob("*.csv")):
        copy(BIO, f"tables/{p.name}", f"biology_check_first_crossing/tables/{p.name}", data)
    for f in ("summary.md", "MANIFEST.sha256"):  # not listed in the run's own manifest
        copy(BIO, f, f"biology_check_first_crossing/{f}", data, manifest=None)
    stale = [name for name, h in recorded(Path(data) / "MANIFEST.sha256").items()
             if not (Path(data) / name).is_file() or sha(Path(data) / name) != h]
    print("copied; files that differ from their MANIFEST.sha256 line (derived files not yet rebuilt):", ", ".join(stale) or "none")


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser(description="copy the sweep (and, without --refit-sweep, biology check) tables into paper/figure_data")
    ap.add_argument("--refit-sweep", help="a sweep analysis folder: copy only its sweep tables (copy_run_tables)")
    ap.add_argument("--data", default=str(DATA), help="destination folder (default paper/figure_data)")
    a = ap.parse_args()
    if a.refit_sweep:
        copy_run_tables(Path(a.refit_sweep), Path(a.data))
    else:
        main(Path(a.data))
