"""Shared selection logic of the to-do pass (eight tasks, the five degenerate embeddings excluded).

Everything that picks a strength or a setting reads paper/figure_data/metric_scores.csv (one row per fit used and seed) through this
module: seed_noise_tuned.py, rescaled_score_check.py, fig5_reach_check.py, todo_numbers.py and the figure scripts fig_scores.py, fig4.py.
Scores per fit: batch score B = mean of the 5 batch metrics; biology score C = mean of the biology metrics that exist (NaN skipped; the
rule no_isolated also drops the two isolated-label metrics); selection score S = 0.4 B + 0.6 C (no rescaling). A seed mean is the mean
over the fits used (the excluded degenerate fits are not in metric_scores.csv); SD uses ddof = 1.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BATCH = ["ASW_label/batch", "PCR_batch", "graph_conn", "kBET", "iLISI"]
BIO = ["NMI_cluster/label", "ARI_cluster/label", "ASW_label", "cell_cycle_conservation", "isolated_label_F1",
       "isolated_label_silhouette", "cLISI", "trajectory"]
ISOLATED = ["isolated_label_F1", "isolated_label_silhouette"]
RULES = ("available", "no_isolated")  # biology = mean of the metrics that exist (NaN skipped) | the same without ISOLATED
SIX = ["pancreas", "lung", "immune", "atac_small", "atac_large", "immune_hum_mou"]
TASKS = SIX + ["sim1", "sim2"]
PAPER_ORDER = ["atac_large", "immune", "pancreas", "lung", "atac_small", "immune_hum_mou", "sim1", "sim2"]  # order of the figures
PENALTIES = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
STRONG = ["pooled", "reference", "discriminator"]  # the three penalties that reach a strong batch level (Figure 5)
PEN_LABEL = {"discriminator": "JS discriminator", "reference": "reference critic", "pooled": "pooled critic",
             "barycenter": "barycenter critic", "mmd": "MMD", "sinkhorn": "Sinkhorn"}
COND_LABEL = {1: "batch-conditioned decoder", 0: "unconditioned decoder"}
# key: (label, fixed setting `arm|strength|dims` or None, family whose best 10-dimension setting is taken or None)
TOOLS = {"scvi_adv": ("scvi-tools adversary", "scvi_adv|0|10", None),
         "harmony50": ("Harmony, 50 PCs (default)", "harmony|2|50", None),
         "harmony10": ("Harmony, 10 dims (tuned)", None, "harmony"),
         "scanorama100": ("Scanorama, 100 dims (default)", "scanorama|20|100", None),
         "scanorama10": ("Scanorama, 10 dims (tuned)", None, "scanorama"),
         "sysvi10": ("sysVI, 10 dims (tuned)", None, "sysvi"),
         "pca50": ("PCA, 50 dims", "pca|0|50", None),
         "pca10": ("PCA, 10 dims", "pca|0|10", None),
         "scanvi": ("scANVI", "scanvi|0|10", None)}
PLACEMENT_TOOLS = {"scvi_adv": "scvi-tools adversary", "harmony50": "Harmony, 50 PCs", "scanorama100": "Scanorama, 100 dims",
                   "sysvi10": "sysVI", "pca50": "PCA, 50 dims"}
KEYS = ["none"] + PENALTIES + list(TOOLS)


def bio_columns(rule):
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
    return [b for b in BIO if rule == "available" or b not in ISOLATED]


def selection(df, bio=BIO):
    """0.4 x mean of the batch metrics + 0.6 x mean of the biology metrics that exist, for a table with one column per metric."""
    return 0.4 * df[BATCH].mean(axis=1) + 0.6 * df[bio].mean(axis=1)


def load_fits(fd, rule="available"):
    """metric_scores.csv of folder fd with B, C and S added to every fit; stops on a missing task, column or batch metric."""
    bio = bio_columns(rule)
    m = pd.read_csv(Path(fd) / "metric_scores.csv")
    need = ["experiment", "task", "arm", "lam", "cond", "seed", "setting"] + BATCH + BIO
    if [c for c in need if c not in m.columns]:
        raise ValueError(f"metric_scores.csv lacks columns {[c for c in need if c not in m.columns]}")
    if set(TASKS) - set(m.task):
        raise ValueError(f"metric_scores.csv has no fits for tasks {sorted(set(TASKS) - set(m.task))}")
    m = m[m.task.isin(TASKS)].copy()
    if m[BATCH].isna().any().any():
        raise ValueError("a batch metric is missing in metric_scores.csv")
    m["B"] = m[BATCH].mean(axis=1)
    m["C"] = m[bio].mean(axis=1)
    if m.C.isna().any():
        raise ValueError("a fit has no biology metric")
    m["S"] = 0.4 * m.B + 0.6 * m.C
    return m


def seed_means(fits):
    """Seed mean of every metric, B, C and S per task, decoder, arm, strength and setting, with the SD of S (ddof 1) and the fit count."""
    g = fits.groupby(["task", "cond", "arm", "lam", "setting"])
    out = g[BATCH + BIO + ["B", "C", "S"]].mean()
    out["S_sd"], out["n"] = g.S.std(), g.size()
    return out.reset_index()


def selections(means, keys=None, conds=(1, 0)):
    """One row per task and key: conditioned or unconditioned scVI ('none', one row per decoder in conds), each penalty at its tuned
    strength (the strength > 0 with the highest seed-mean S, per decoder in conds) and each tool setting (TOOLS; a tool row carries one
    value per task whatever the decoder: its setting must be fitted once per task). Stops when a requested row has no fits."""
    keys = KEYS if keys is None else keys
    m = means.assign(dims=means.setting.str.split("|").str[2])
    rows = []

    def add(x, key, label, error, one=False):
        if x.empty:
            raise ValueError(error)
        if one and len(x) != 1:
            raise ValueError(f"{len(x)} rows for {label} on {x.task.iloc[0]}, expected 1")
        rows.append(x.loc[x.S.idxmax()].drop("dims").to_dict() | dict(key=key, label=label))

    for t in TASKS:
        d = m[m.task == t]
        for k in keys:
            if k == "none":
                for c in conds:
                    label = "conditioned scVI" if c else "unconditioned scVI"
                    add(d[(d.arm == "none") & (d.cond == c)], k, label, f"{t}: no fits for {label}", one=True)
            elif k in PENALTIES:
                for c in conds:
                    add(d[(d.arm == k) & (d.cond == c) & (d.lam > 0)], k, PEN_LABEL[k],
                        f"no fits for {t} {k}" + ("" if c else " with the unconditioned decoder"))
            else:
                label, setting, family = TOOLS[k]
                x = d[d.setting == setting] if family is None else d[(d.arm == family) & (d.dims == "10")]
                add(x, k, label, f"{t}: no fits for {label}", one=family is None)
    return pd.DataFrame(rows).reset_index(drop=True)


def _by_task(sel, key, cond=None, col="S"):
    x = sel[sel.key == key] if cond is None else sel[(sel.key == key) & (sel.cond == cond)]
    if sorted(x.task) != sorted(TASKS):
        raise ValueError(f"{key}: expected one row per task, found {len(x)}")
    return x.set_index("task")[col]


def score_points(sel):
    """fig_scores_points.csv: decoder, method, task, d = S minus conditioned scVI's S (tuned penalty under each decoder; unconditioned
    scVI; the eight tools and scANVI, which carry one value per task, under the batch-conditioned decoder; scANVI under both)."""
    base = _by_task(sel, "none", 1)
    rows = []

    def add(dec, label, s):
        rows.extend(dict(decoder=COND_LABEL[dec], method=label, task=t, d=float(s[t] - base[t])) for t in TASKS)

    for a in PENALTIES:
        add(1, PEN_LABEL[a], _by_task(sel, a, 1))
    for k in TOOLS:
        if k != "scanvi":
            add(1, TOOLS[k][0], _by_task(sel, k))
    add(1, "scANVI", _by_task(sel, "scanvi"))
    add(0, "unconditioned scVI", _by_task(sel, "none", 0))
    for a in PENALTIES:
        add(0, PEN_LABEL[a], _by_task(sel, a, 0))
    add(0, "scANVI", _by_task(sel, "scanvi"))
    return pd.DataFrame(rows)


def placement_points(sel):
    """fig4_points.csv: batch (B) and biology (C) score of conditioned scVI, each tuned penalty (batch-conditioned decoder) and five tools,
    and their change from conditioned scVI's (dB, dC)."""
    rows = []
    b0, c0 = _by_task(sel, "none", 1, "B"), _by_task(sel, "none", 1, "C")
    methods = [(a, PEN_LABEL[a], 1) for a in PENALTIES] + [(k, label, None) for k, label in PLACEMENT_TOOLS.items()]
    for t in TASKS:
        rows.append(dict(method="conditioned scVI", task=t, B=b0[t], C=c0[t], dB=0.0, dC=0.0))
        for k, label, cond in methods:
            x = sel[(sel.key == k) & (sel.task == t)]
            x = x if cond is None else x[x.cond == cond]
            if len(x) != 1:
                raise ValueError(f"{t} {k}: expected one row, found {len(x)}")
            r = x.iloc[0]
            rows.append(dict(method=label, task=t, B=r.B, C=r.C, dB=r.B - b0[t], dC=r.C - c0[t]))
    return pd.DataFrame(rows)


def strong_curves(fits, omit_seed=None):
    """Seed-mean batch and biology curve of each penalty on the batch-conditioned decoder, strength 0 (conditioned scVI) included as the
    first point of every curve; omit_seed drops every fit of that seed (penalties and conditioned scVI)."""
    f = fits[(fits.experiment == "A1") & (fits.cond == 1) & fits.arm.isin(["none"] + PENALTIES)]
    if omit_seed is not None:
        if omit_seed not in set(f.seed):
            raise ValueError(f"seed {omit_seed} has no fits")
        f = f[f.seed != omit_seed]
    mean = f.groupby(["task", "arm", "lam"], as_index=False)[["B", "C"]].mean()
    return pd.concat([mean[mean.arm.isin(PENALTIES)]] + [mean[mean.arm == "none"].assign(arm=a) for a in PENALTIES], ignore_index=True)


def strong_reading(cv):
    """Figure 5 on a curve table (columns task, arm, lam, B, C; strength 0 present on every curve). Per task the shared level is the
    lowest of the highest batch scores of the pooled critic, reference critic and JS discriminator. Per task and penalty: max_B, b0
    (conditioned scVI's batch score), level, reaches (max_B >= level) and, for the three, cost = (highest biology among curve points with
    B >= level) - conditioned scVI's biology, lam (that point's strength; ties go to the smaller strength) and least_loss (1 for the
    three-penalty arm with the highest cost; ties go to the first of STRONG)."""
    cv = cv.sort_values(["task", "arm", "lam"])
    if cv[["lam", "B", "C"]].isna().any().any():
        raise ValueError("NaN in the curve table")
    rows = []
    for t in TASKS:
        e = cv[cv.task == t]
        z = e[e.lam == 0]
        if set(e.arm) < set(PENALTIES) or len(z) != len(set(e.arm)) or z.B.nunique() != 1 or z.C.nunique() != 1:
            raise ValueError(f"{t}: every penalty needs one strength-0 point, all equal")
        b0, c0 = z.B.iloc[0], z.C.iloc[0]
        lvl = min(e[e.arm == a].B.max() for a in STRONG)
        cost, lam = {}, {}
        for a in STRONG:
            g = e[(e.arm == a) & (e.B >= lvl)]
            cost[a], lam[a] = g.C.max() - c0, g.lam[g.C.idxmax()]
        best = max(cost, key=cost.get)
        for a in PENALTIES:
            mb = e[e.arm == a].B.max()
            rows.append(dict(task=t, arm=a, max_B=mb, b0=b0, level=lvl, reaches=int(mb >= lvl), cost=cost.get(a, np.nan),
                             lam=lam.get(a, np.nan), least_loss=int(a == best)))
    return pd.DataFrame(rows)


def strong_points(cv):
    """fig5_strong_points.csv: panel a = highest batch score of each penalty minus conditioned scVI's; panel b = the cost of the three
    strong penalties at the shared level (columns panel, task, arm, value, level; level only in panel b)."""
    r = strong_reading(cv).set_index(["task", "arm"])
    rows = []
    for t in TASKS:
        rows += [dict(panel="a", task=t, arm=a, value=r.at[(t, a), "max_B"] - r.at[(t, a), "b0"]) for a in PENALTIES]
        rows += [dict(panel="b", task=t, arm=a, level=r.at[(t, a), "level"], value=r.at[(t, a), "cost"]) for a in STRONG]
    return pd.DataFrame(rows)


def seed_omitted(fits):
    """strong_seed_omitted.csv: the Figure 5 reading of the three strong penalties repeated with every fit of one seed omitted
    (omitted_seed, task, arm, lam_all_seeds, lam_seed_omitted, value = cost with the seed omitted, least_loss with the seed omitted)."""
    seeds = sorted(fits[(fits.experiment == "A1") & (fits.cond == 1) & (fits.arm == "none")].seed.unique())
    if seeds != [100, 101, 102]:
        raise ValueError(f"expected training seeds 100-102, found {seeds}")
    full = strong_reading(strong_curves(fits)).set_index(["task", "arm"])
    rows = []
    for s in seeds:
        part = strong_reading(strong_curves(fits, s)).set_index(["task", "arm"])
        rows += [dict(omitted_seed=s, task=t, arm=a, lam_all_seeds=full.at[(t, a), "lam"], lam_seed_omitted=part.at[(t, a), "lam"],
                      value=part.at[(t, a), "cost"], least_loss=int(part.at[(t, a), "least_loss"])) for t in TASKS for a in STRONG]
    return pd.DataFrame(rows)
