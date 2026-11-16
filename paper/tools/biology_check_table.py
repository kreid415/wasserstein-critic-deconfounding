"""Table S10 and Res-5 summaries from the archived first-crossing biology check.

Run from the tree root: python paper/tools/biology_check_table.py.
Only summary arithmetic from the existing check; no fits or new readouts.
Harmony, Scanorama and sysVI are read on each real task at their placement setting (the `lam` of transfer_strength.csv, 10
dimensions) and PCA at lam=0,dim=10 (Pass 31); tool_settings="all" gives the earlier means over every scored setting (Pass 24).
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "figure_data"
REAL = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
PEN = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
BASE = ["scvi_adv", "scanvi", "sysvi", "harmony", "scanorama", "pca"]
LABEL = dict(zip(PEN + ["scvi"] + BASE, ["JS discriminator", "Reference critic", "Pooled critic", "Barycenter critic",
             "MMD", "Sinkhorn", "Plain scVI", "scvi-tools adversary", "scANVI (labels)", "sysVI", "Harmony", "Scanorama", "PCA"]))
COLS = ["purity_diff", "rare_purity_diff", "rare_lt_recall_diff", "marker_jaccard", "marker_jaccard_diff"]
TOOLS = ["sysvi", "harmony", "scanorama", "pca"]  # several scored settings; one per task in the placement reading


def placement_setting(transfer, method, task):
    """The setting label of summary.csv at which a tool is placed against plain scVI on a task (never best_lam)."""
    if method == "pca":
        return "lam=0,dim=10"
    t = transfer[(transfer.family == method) & (transfer.task == task)]
    assert sorted(t.cond) == [0, 1] and (t.lam == t.lam.iloc[0]).all(), (method, task, t[["cond", "lam"]].values.tolist())
    return f"lam={t.lam.iloc[0]:g},dim=10"


def summarize(data=DATA, tool_settings="placement"):
    if tool_settings not in ("placement", "all"):
        raise ValueError(f"tool_settings must be 'placement' or 'all', not {tool_settings!r}")
    run = data / "biology_check_first_crossing"
    record = json.loads((run / "biology_check.json").read_text())
    assert record["strengths"]["sha256"] == hashlib.sha256((data / "first_crossing_strength.csv").read_bytes()).hexdigest()
    strengths = pd.read_csv(data / "first_crossing_strength.csv").set_index(["task", "cond", "arm"])
    summ = pd.read_csv(run / "tables/summary.csv")
    bym = pd.read_csv(run / "tables/summary_by_method.csv")
    for r in summ[summ.method.isin(PEN)].itertuples():
        assert r.lam == strengths.loc[(r.task, int(r.decoder == "conditioned"), r.method), "lam"]
    transfer = pd.read_csv(data / "transfer_strength.csv") if tool_settings == "placement" else None
    rows = []
    for method in PEN + ["scvi"] + BASE:
        for decoder in bym[bym.method == method].decoder.unique():
            g = bym[(bym.task_group == "real") & (bym.method == method) & (bym.decoder == decoder)]
            s = summ[summ.task.isin(REAL) & (summ.method == method) & (summ.decoder == decoder)]
            assert len(g) and len(s) and g.purity_n.min() >= 5
            if tool_settings == "placement" and method in TOOLS:
                picks = []
                for task in REAL:
                    p = s[(s.task == task) & (s.setting == placement_setting(transfer, method, task))]
                    assert len(p) == 1, (method, task, len(p))
                    picks.append(p)
                s = pd.concat(picks)
                assert s.purity_diff_mean.notna().all(), (method, s.task[s.purity_diff_mean.isna()].tolist())
                means, n = {c: float(s[c + "_mean"].mean()) for c in COLS}, 1
            else:
                means, n = {c: float(g[c].mean()) for c in COLS}, len(g)
            rows.append(dict(method=method, decoder=decoder, settings=n,
                             seed_sd=None if s.purity_diff_sd.isna().all() else float(s.purity_diff_sd.mean()),
                             **means))
    rare = summ[summ.task.isin(REAL) & summ.method.isin(PEN) & summ.rare_purity_diff_mean.notna()]
    ft = pd.read_csv(run / "tables/lung_fit_types.csv")
    ion = ft[(ft.celltype == "Ionocytes") & (ft.method == "discriminator") & (ft.decoder == "conditioned")]
    assert len(ion) == 3 and ion.n_cells.nunique() == 1
    return dict(rows=rows, rare_cells=len(rare), rare_negative=int((rare.rare_purity_diff_mean < 0).sum()),
                ionocytes=dict(n=int(ion.n_cells.iloc[0]), purity_diff=float(ion.purity_diff.mean()),
                               recall=float(ion.lt_recall.mean()), plain_recall=float(ion.ref_lt_recall.mean())))


def tuned_setting(transfer, method, task):
    """The setting label of summary.csv at which a tool scores best on a task (best_lam of transfer_strength.csv, 10 dimensions;
    Pass 40 tuned frame). The tools do not depend on the decoder, so both decoders must give the same best_lam."""
    if method == "pca":
        return "lam=0,dim=10"
    t = transfer[(transfer.family == method) & (transfer.task == task)]
    assert sorted(t.cond) == [0, 1] and (t.best_lam == t.best_lam.iloc[0]).all(), (method, task, t[["cond", "best_lam"]].values.tolist())
    return f"lam={t.best_lam.iloc[0]:g},dim=10"


# default-size settings shown next to the tuned 10-dimension tools (Pass 40): row name -> (method in summary.csv, setting)
DEFAULTS = {"harmony_default": ("harmony", "lam=2,dim=50"), "scanorama_default": ("scanorama", "lam=20,dim=100"),
            "pca50": ("pca", "lam=0,dim=50")}
LABEL.update({"harmony_default": "Harmony, 50 PCs (default)", "scanorama_default": "Scanorama, 100 dims (default)",
              "pca50": "PCA, 50 dims"})


def task_rows(data=DATA, tool_settings="placement"):
    """The per-task rows of summary.csv on the six real tasks, every method and decoder. tool_settings="placement": Harmony,
    Scanorama and sysVI at their placement setting and PCA at lam=0,dim=10 (the reading of Table S10). tool_settings="tuned"
    (Pass 40, Figure fig_downstream.py): Harmony, Scanorama and sysVI at their best 10-dimension setting on the task, PCA at
    lam=0,dim=10, scANVI left out, plus the default-size rows of DEFAULTS."""
    if tool_settings not in ("placement", "tuned"):
        raise ValueError(f"tool_settings must be 'placement' or 'tuned', not {tool_settings!r}")
    pick = placement_setting if tool_settings == "placement" else tuned_setting
    summ = pd.read_csv(data / "biology_check_first_crossing/tables/summary.csv")
    transfer = pd.read_csv(data / "transfer_strength.csv")
    real = summ[summ.task.isin(REAL)]
    out = []
    for (method, decoder), s in real.groupby(["method", "decoder"]):
        if tool_settings == "tuned" and method == "scanvi":
            continue
        if method in TOOLS:
            s = s[s.setting == s.task.map(lambda t: pick(transfer, method, t))]
        assert sorted(s.task) == sorted(REAL), (method, decoder, sorted(s.task))
        out.append(s)
    if tool_settings == "tuned":
        for name, (method, setting) in DEFAULTS.items():
            s = real[(real.method == method) & (real.setting == setting)].assign(method=name)
            assert sorted(s.task) == sorted(REAL), (name, sorted(s.task))
            out.append(s)
    return pd.concat(out, ignore_index=True)


def tuned_means(data=DATA):
    """Mean over the real tasks with a value of each downstream difference, per method and decoder, in the tuned reading
    (written to figure_data/res5_biology_tuned.json; fig_downstream.py checks its means against it)."""
    rows = []
    for (method, decoder), s in task_rows(data, "tuned").groupby(["method", "decoder"], sort=False):
        rows.append(dict(method=method, decoder=decoder, **{c: float(s[c + "_mean"].dropna().mean()) for c in COLS},
                         n_tasks={c: int(s[c + "_mean"].notna().sum()) for c in COLS}))
    return dict(tool_settings="tuned", rows=rows)


def signed(x):
    return "$0.000$" if abs(x) < 0.0005 else f"${x:+.3f}$"


def table_lines(summary, counts=False):
    """Table S10 rows; counts=True adds each baseline's number of settings in parentheses (the Pass 24 table)."""
    rows = []
    for method in PEN + ["scvi"] + BASE:
        for decoder in ("conditioned", "unconditioned", "none"):
            g = [r for r in summary["rows"] if r["method"] == method and r["decoder"] == decoder]
            if not g:
                continue
            r = g[0]
            name = LABEL[method] if decoder != "unconditioned" else ""
            if method in BASE and counts:
                name += f" ({r['settings']})"
            dec = decoder if method in PEN + ["scvi", "scvi_adv"] else "--"
            sd = "n/a" if r["seed_sd"] is None else f"{r['seed_sd']:.3f}"
            rows.append(f"{name} & {dec} & {signed(r['purity_diff'])} & {sd} & {signed(r['rare_purity_diff'])} & "
                        f"{signed(r['rare_lt_recall_diff'])} & {r['marker_jaccard']:.3f} & {signed(r['marker_jaccard_diff'])} " + r"\\")
    return rows


if __name__ == "__main__":  # pragma: no cover  # CLI; summarize and table_lines are tested
    (DATA / "res5_biology.json").write_text(json.dumps(summarize(), indent=1) + "\n")
    # the earlier reading (means over every scored setting), kept for the Pass 24 ledger rows and Supplementary Note 12
    (DATA / "res5_biology_all_settings.json").write_text(json.dumps(summarize(tool_settings="all"), indent=1) + "\n")
    # Pass 40: tools at their best 10-dimension setting plus the default-size rows (figure fig_downstream.py)
    (DATA / "res5_biology_tuned.json").write_text(json.dumps(tuned_means(), indent=1) + "\n")
