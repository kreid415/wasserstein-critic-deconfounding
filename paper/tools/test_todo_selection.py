"""Tests of todo_selection.py, the selection logic shared by the numbers of the to-do pass, on made-up fits with known answers
(run from the repository root: python -m pytest paper/tools/test_todo_selection.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import todo_selection as ts  # noqa: E402

BIO_VALUE = {"NMI_cluster/label": .6, "ARI_cluster/label": .6, "ASW_label": .6, "cLISI": .6, "cell_cycle_conservation": np.nan,
             "trajectory": np.nan, "isolated_label_F1": .3, "isolated_label_silhouette": .3}   # biology = 0.5 (available) or 0.6 (no_isolated)
OTHER_SETTINGS = [("harmony|0|10", .54), ("harmony|2|10", .57), ("harmony|2|50", .9), ("scanorama|2|10", .5), ("scanorama|5|10", .58),
                  ("scanorama|20|100", .4), ("pca|0|10", .3), ("pca|0|50", .35)]   # fitted once; the 50- and 100-dimension rows are traps for the 10-dimension pick


def scores(tmp_path):
    """metric_scores.csv with known answers: penalties best at strength 10 (conditioned decoder) and 1 (unconditioned), batch score b per fit
    plus 0.001 x (seed - 100), so the seed mean adds 0.001 and the SD of the batch score is 0.001."""
    rows = []

    def add(task, arm, lam, cond, seed, setting, b, exp="A1"):
        rows.append(dict(experiment=exp, task=task, arm=arm, lam=lam, cond=cond, seed=seed, setting=setting, **{m: b for m in ts.BATCH}, **BIO_VALUE))

    for t in ts.TASKS:
        for seed in (100, 101, 102):
            o = 0.001 * (seed - 100)
            for cond in (1, 0):
                add(t, "none", 0.0, cond, seed, "none|0|10", (0.5 if cond else 0.45) + o)
                for a in ts.PENALTIES:
                    for lam in (1.0, 10.0, 100.0):
                        add(t, a, lam, cond, seed, f"{a}|{lam:g}|10", (0.55 if lam == (10.0 if cond else 1.0) else 0.51) + o)
            add(t, "scvi_adv", 0.0, 1, seed, "scvi_adv|0|10", 0.52 + o, "X1")
            add(t, "scanvi", 0.0, 1, seed, "scanvi|0|10", 0.56 + o, "X13")
            for lam in (1.0, 2.0):
                add(t, "sysvi", lam, 1, seed, f"sysvi|{lam:g}|10", 0.53 + 0.01 * lam + o, "X13")
        for setting, b in OTHER_SETTINGS:
            arm, lam, _ = setting.split("|")
            add(t, arm, float(lam), 0, 100, setting, b, "X13")
    pd.DataFrame(rows).to_csv(tmp_path / "metric_scores.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("rule, bio", [("available", 0.5), ("no_isolated", 0.6)])
def test_selections_and_points_on_known_fits(tmp_path, rule, bio):  # test-reason: known-answer check of the tuned strength per decoder, the 10-dimension tool picks (the 50- and 100-dimension rows must not be taken), NaN-skipping biology scores, both rules, SD and fit count, and the two points tables
    fits = ts.load_fits(scores(tmp_path), rule)
    assert fits.C.iloc[0] == pytest.approx(bio) and fits.S.iloc[0] == pytest.approx(0.4 * fits.B.iloc[0] + 0.6 * bio)
    means = ts.seed_means(fits)
    assert ts.selection(means, ts.bio_columns(rule)).tolist() == pytest.approx(means.S.tolist())   # the helper the replication scripts import
    sel = ts.selections(means)
    S = lambda b: 0.4 * b + 0.6 * bio
    assert len(sel) == 8 * (2 + 6 * 2 + 9) and set(sel.task) == set(ts.TASKS)
    pick = lambda key, cond=None: sel[(sel.key == key) & (sel.task == "lung") & ((sel.cond == cond) if cond is not None else True)].iloc[0]
    assert pick("none", 1).S == pytest.approx(S(0.501)) and pick("none", 0).S == pytest.approx(S(0.451))
    for a in ts.PENALTIES:
        assert pick(a, 1).lam == 10 and pick(a, 0).lam == 1 and pick(a, 1).S == pytest.approx(S(0.551)) and pick(a, 1).n == 3
    assert pick("mmd", 1).S_sd == pytest.approx(0.4 * 0.001)
    assert [pick(k).setting for k in ("scvi_adv", "harmony50", "harmony10", "scanorama100", "scanorama10", "sysvi10", "pca50", "pca10", "scanvi")] == [
        "scvi_adv|0|10", "harmony|2|50", "harmony|2|10", "scanorama|20|100", "scanorama|5|10", "sysvi|2|10", "pca|0|50", "pca|0|10", "scanvi|0|10"]
    assert pick("harmony10").n == 1 and np.isnan(pick("harmony10").S_sd)
    sp = ts.score_points(sel)
    d = lambda dec, m, t="lung": sp[(sp.decoder == dec) & (sp.method == m) & (sp.task == t)].d.iloc[0]
    assert len(sp) == 184 and d(ts.COND_LABEL[1], "JS discriminator") == pytest.approx(0.4 * 0.05)
    assert d(ts.COND_LABEL[0], "JS discriminator") == pytest.approx(0.4 * 0.05)    # the unconditioned decoder is tuned on its own (strength 1)
    assert d(ts.COND_LABEL[0], "unconditioned scVI") == pytest.approx(-0.4 * 0.05) and d(ts.COND_LABEL[1], "Harmony, 10 dims (tuned)") == pytest.approx(0.4 * 0.069)
    assert d(ts.COND_LABEL[0], "scANVI") == d(ts.COND_LABEL[1], "scANVI") and d(ts.COND_LABEL[1], "scANVI") == pytest.approx(0.4 * 0.06)
    pp = ts.placement_points(sel)
    assert len(pp) == 96 and list(pp.columns) == ["method", "task", "B", "C", "dB", "dC"]
    r = pp[(pp.method == "JS discriminator") & (pp.task == "lung")].iloc[0]
    assert (r.B, r.dB, r.dC) == (pytest.approx(0.551), pytest.approx(0.05), pytest.approx(0)) and r.C == pytest.approx(bio)
    assert (pp[pp.method == "conditioned scVI"][["dB", "dC"]] == 0).all().all() and "sysVI" in set(pp.method)


def strong_fits():
    """Conditioned-decoder fits of the six penalties: the pooled critic reaches batch 0.9 (lowest of the three strong penalties' best: 0.8),
    its strength 100 has biology 0.50, 0.50, 0.62 in the three seeds (mean 0.54 < 0.55 at strength 10), reference critic and JS discriminator tie."""
    rows = []

    def add(task, arm, lam, seed, B, C):
        rows.append(dict(experiment="A1", task=task, cond=1, arm=arm, lam=lam, seed=seed, B=B, C=C))

    for t in ts.TASKS:
        for seed in (100, 101, 102):
            add(t, "none", 0.0, seed, 0.5, 0.7)
            for a in ts.PENALTIES:
                if a == "pooled":
                    add(t, a, 10.0, seed, 0.8, 0.55)
                    add(t, a, 100.0, seed, 0.9, {100: 0.50, 101: 0.50, 102: 0.62}[seed])
                elif a in ("reference", "discriminator"):
                    add(t, a, 10.0, seed, 0.8, 0.5)
                    add(t, a, 100.0, seed, 0.8, 0.5)
                else:
                    add(t, a, 10.0, seed, 0.6, 0.6)
    return pd.DataFrame(rows)


def test_strong_reading_and_leave_one_seed_out_on_known_curves():  # test-reason: known-answer check of the shared level, the cost, ties (smaller strength, first strong penalty), the points table of Figure 5 and the leave-one-seed-out choices
    fits = strong_fits()
    r = ts.strong_reading(ts.strong_curves(fits)).set_index(["task", "arm"])
    assert len(r) == 8 * 6
    for t in ts.TASKS:
        assert (r.at[(t, "pooled"), "level"], r.at[(t, "pooled"), "max_B"], r.at[(t, "mmd"), "reaches"], r.at[(t, "reference"), "reaches"]) == (
            pytest.approx(0.8), pytest.approx(0.9), 0, 1)
        assert r.at[(t, "pooled"), "cost"] == pytest.approx(-0.15) and r.at[(t, "pooled"), "lam"] == 10 and r.at[(t, "pooled"), "least_loss"] == 1
        assert r.at[(t, "reference"), "cost"] == pytest.approx(-0.2) and r.at[(t, "discriminator"), "lam"] == 10     # tie: smaller strength
        assert r.loc[t].least_loss.sum() == 1 and np.isnan(r.at[(t, "mmd"), "cost"])
    p = ts.strong_points(ts.strong_curves(fits))
    assert p.groupby("panel").size().to_dict() == {"a": 48, "b": 24} and list(p.columns) == ["panel", "task", "arm", "value", "level"]
    assert np.allclose(p[(p.panel == "a") & (p.arm == "pooled")].value, 0.4) and np.allclose(p[p.panel == "b"].level, 0.8)
    so = ts.seed_omitted(fits)
    assert len(so) == 72 and list(so.columns) == ["omitted_seed", "task", "arm", "lam_all_seeds", "lam_seed_omitted", "value", "least_loss"]
    changed = (so.lam_seed_omitted != so.lam_all_seeds)[so.arm == "pooled"].groupby(so.omitted_seed).sum()
    assert changed.to_dict() == {100: 8, 101: 8, 102: 0} and not (so.lam_seed_omitted != so.lam_all_seeds)[so.arm != "pooled"].any()
    assert np.allclose(so[(so.arm == "pooled") & (so.omitted_seed == 100)].value, -0.14)
    assert so.least_loss.groupby([so.omitted_seed, so.task]).sum().eq(1).all()


def bad_scores(edit):
    def case(tmp_path):
        m = pd.read_csv(scores(tmp_path) / "metric_scores.csv")
        edit(m).to_csv(tmp_path / "metric_scores.csv", index=False)
        return tmp_path
    return case


def load(edit):
    return lambda tmp_path: ts.load_fits(bad_scores(edit)(tmp_path))


def run_selections(edit, **kw):
    def case(tmp_path):
        return ts.selections(ts.seed_means(ts.load_fits(bad_scores(edit)(tmp_path))), **kw)
    return case


NOT_LUNG_MMD = lambda m: m[~((m.task == "lung") & (m.arm == "mmd"))]
CASES = [
    ("no fits for tasks", load(lambda m: m[m.task != "pancreas"]), "no fits for tasks"),
    ("missing column", load(lambda m: m.drop(columns="kBET")), "lacks columns"),
    ("batch NaN", load(lambda m: m.assign(kBET=m.kBET.where(m.index != 5))), "batch metric is missing"),
    ("no biology metric", load(lambda m: m.assign(**{b: m[b].where(m.index != 5) for b in ts.BIO})), "no biology metric"),
    ("penalty without fits", run_selections(NOT_LUNG_MMD), "no fits for lung mmd"),
    ("penalty without unconditioned fits", run_selections(lambda m: m[~((m.task == "lung") & (m.arm == "mmd") & (m.cond == 0))]),
     "no fits for lung mmd with the unconditioned decoder"),
    ("tool without fits", run_selections(lambda m: m[~((m.task == "lung") & (m.arm == "sysvi"))]), "lung: no fits for sysVI"),
    ("scVI without fits", run_selections(lambda m: m[~((m.task == "lung") & (m.arm == "none") & (m.cond == 0))]), "lung: no fits for unconditioned scVI"),
    ("fixed setting fitted with both decoders", run_selections(lambda m: pd.concat([m, m[(m.task == "lung") & (m.setting == "pca|0|50")].assign(cond=1)])),
     "2 rows for PCA, 50 dims on lung"),
    ("task row missing from the points", lambda tmp: ts.score_points(ts.selections(ts.seed_means(ts.load_fits(scores(tmp)))).query("not (key == 'scanvi' and task == 'lung')")),
     "scanvi: expected one row per task"),
    ("placement row missing", lambda tmp: ts.placement_points(ts.selections(ts.seed_means(ts.load_fits(scores(tmp)))).query("not (key == 'pca50')")),
     "pca50: expected one row"),
    ("unknown rule", lambda tmp: ts.load_fits(scores(tmp), "strict"), "rule must be one of"),
    ("NaN in the curves", lambda tmp: ts.strong_reading(ts.strong_curves(strong_fits()).assign(B=np.nan)), "NaN in the curve table"),
    ("no strength 0", lambda tmp: ts.strong_reading(ts.strong_curves(strong_fits()).query("lam > 0")), "strength-0 point"),
    ("seeds", lambda tmp: ts.seed_omitted(strong_fits().query("seed != 102")), "expected training seeds 100-102"),
    ("omitted seed without fits", lambda tmp: ts.strong_curves(strong_fits(), 7), "seed 7 has no fits"),
]


@pytest.mark.parametrize("case, msg", [(c, m) for _, c, m in CASES], ids=[n for n, _, _ in CASES])
def test_stops_on_bad_input(tmp_path, case, msg):  # test-reason: fail-loud rule of the shared selection logic: a missing task, column, metric, fit, seed or strength-0 point must stop the analysis with a specific message, not give a partial table
    with pytest.raises(ValueError, match=msg):
        case(tmp_path)
