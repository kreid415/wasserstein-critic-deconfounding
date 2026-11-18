"""Main Figure 3, selection scores (file fig_scores.py / fig_scores.png), 2 x 2: top batch-conditioned decoder, bottom unconditioned decoder;
left (a, c) per-task gains, right (b, d) counts of tasks above conditioned scVI.
Selection score S = 0.4 x batch score + 0.6 x biology score (scIB's weights, unscaled means over seeds). Penalties: at the strength with the
highest S on that task and decoder (figure_data/transfer_strength.csv best_S, the best of the fitted strengths above 0). Harmony, Scanorama
and sysVI at 10 dimensions: at their best setting on that task (transfer_strength.csv best_S over the 10-dimension grid). Fixed settings
(figure_data/single_methods.csv): conditioned scVI none|0|10, scvi-tools adversary scvi_adv|0|10, Harmony at its default 50 PCs harmony|2|50,
Scanorama at its default 100 dimensions scanorama|20|100, PCA pca|0|10 and pca|0|50. The tools do not depend on the decoder, so they are drawn
with the same fits in a-b and c-d.
a, c: per task, each penalty's S minus conditioned scVI's S (dots; same y-scale in a and c), the best of the eight tools on that task (grey
   diamond), and in c unconditioned scVI (cross). Tasks are ordered by the penalties' median gain in a.
b, d: number of the six real tasks on which each method beats conditioned scVI.
Reads figure_data/transfer_strength.csv and single_methods.csv; writes figure_data/fig_scores_points.csv with every value drawn.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D

apply_style()
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9})
ts = pd.read_csv(DATA / "transfer_strength.csv"); ts = ts[ts.task.isin(REAL_TASKS)]
sm = pd.read_csv(DATA / "single_methods.csv"); sm = sm[sm.task.isin(REAL_TASKS)]
assert (sm.S - (0.4 * sm.B + 0.6 * sm.C)).abs().max() < 1e-12
assert (ts.best_S - (0.4 * ts.best_B + 0.6 * ts.best_C)).abs().max() < 1e-12
assert sm[["B", "C", "S"]].notna().all().all() and ts[["best_B", "best_C", "best_S"]].notna().all().all(), "NaN in single_methods.csv or transfer_strength.csv"

TOOLS = [("fixed", "scvi_adv|0|10", "scvi-tools adversary"),
         ("tuned", "harmony", "Harmony, 10 dims (tuned)"), ("fixed", "harmony|2|50", "Harmony, 50 PCs (default)"),
         ("tuned", "scanorama", "Scanorama, 10 dims (tuned)"), ("fixed", "scanorama|20|100", "Scanorama, 100 dims (default)"),
         ("tuned", "sysvi", "sysVI, 10 dims (tuned)"),
         ("fixed", "pca|0|10", "PCA, 10 dims"), ("fixed", "pca|0|50", "PCA, 50 dims")]


def score(kind, key, t, c):
    if kind == "fixed":
        r = sm[(sm.name == key) & (sm.task == t) & (sm.cond == c)]
        assert len(r) == 1, (key, t, c, len(r)); return float(r.S.iloc[0])
    r = ts[(ts.family == key) & (ts.task == t) & (ts.cond == c)]
    assert len(r) == 1, (key, t, c, len(r)); return float(r.best_S.iloc[0])


ref = np.array([score("fixed", "none|0|10", t, 1) for t in REAL_TASKS])
PANELS = {
    1: [("fixed", "none|0|10", 1, "conditioned scVI")] + [("tuned", a, 1, ARM_LABEL[a]) for a in ARMS] + [(k, n, 1, l) for k, n, l in TOOLS],
    0: [("fixed", "none|0|10", 1, "conditioned scVI"), ("fixed", "none|0|10", 0, "unconditioned scVI")]
       + [("tuned", a, 0, ARM_LABEL[a]) for a in ARMS],
}

rows_out = []
for n, c in enumerate([1, 0]):
    keys = PANELS[c]
    S = np.array([[score(k, key, t, cc) for t in REAL_TASKS] for k, key, cc, _ in keys]); D = S - ref
    for (k, key, cc, lab), s_row, d_row in zip(keys, S, D):
        for t, s, d in zip(REAL_TASKS, s_row, d_row):
            rows_out.append(dict(panel="ab"[n], decoder=COND_LABEL[cc], method=lab, setting=k,
                                 task=t, S=s, S_minus_conditioned_scvi=d))
p = pd.DataFrame(rows_out)
assert p[["S", "S_minus_conditioned_scvi"]].notna().all().all(), "NaN in the score table"
p.to_csv(DATA / "fig_scores_points.csv", index=False)
PEN = {ARM_LABEL[a]: a for a in ARMS}
SHORT_T = {"immune_hum_mou": "human–\nmouse", "atac_small": "ATAC\nsmall", "atac_large": "ATAC\nlarge"}
a = p[p.panel == "a"]; b = p[p.panel == "b"]
G = lambda d, m, t: d[(d.method == m) & (d.task == t)].S_minus_conditioned_scvi.iloc[0]
med = {t: np.median([G(a, m, t) for m in PEN]) for t in REAL_TASKS}
ORDER = sorted(REAL_TASKS, key=lambda t: -med[t])                    # tasks ordered by the penalties' median gain
OFF = np.linspace(-0.25, 0.25, 6)
TOFF = np.linspace(0.05, 0.38, 8)
TSTYLE = {"scvi-tools adversary": ("P", True), "Harmony, 50 PCs (default)": ("s", True), "Harmony, 10 dims (tuned)": ("s", False),
          "Scanorama, 100 dims (default)": ("^", True), "Scanorama, 10 dims (tuned)": ("^", False), "sysVI, 10 dims (tuned)": ("D", False),
          "PCA, 50 dims": ("v", True), "PCA, 10 dims": ("v", False)}
TORDER = ["scvi-tools adversary", "Harmony, 50 PCs (default)", "Harmony, 10 dims (tuned)", "Scanorama, 100 dims (default)",
          "Scanorama, 10 dims (tuned)", "sysVI, 10 dims (tuned)", "PCA, 50 dims", "PCA, 10 dims"]

def penalty_columns(ax, d, extra=None):
    for i, t in enumerate(ORDER):
        for k, m in enumerate(PEN):
            ax.plot(i + OFF[k], G(d, m, t), "o", color=ARM_COLOR[PEN[m]], ms=4.6, mec="white", mew=0.4, zorder=3)
        if extra: extra(ax, i, t)
    ax.axhline(0, color="#888888", lw=0.8, zorder=1)
    ax.set_xticks(range(6), [SHORT_T.get(t, TASK_LABEL[t]) for t in ORDER])
    ax.set_xlim(-0.6, 5.6)
    ax.tick_params(axis="x", length=0)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

def best_tool(ax, i, t, dx=0.0):                                     # the best of the eight tool rows on this task
    v = max(G(a, m, t) for m in TORDER)
    ax.plot(i + dx, v, "D", color="#9a9a9a", ms=5.2, mec="black", mew=0.5, zorder=4)

pen_handles = [Line2D([], [], color=ARM_COLOR[PEN[m]], marker="o", ms=4.6, ls="none", label=m) for m in PEN]
letter = lambda ax, s: ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

# ---------- 2 x 2: top batch-conditioned, bottom unconditioned ----------
fig = plt.figure(figsize=(7.0, 6.2))
axa = fig.add_axes([0.10, 0.66, 0.46, 0.30]); axb = fig.add_axes([0.78, 0.63, 0.20, 0.33])
axc = fig.add_axes([0.10, 0.23, 0.46, 0.30], sharey=axa); axd = fig.add_axes([0.78, 0.25, 0.20, 0.28])
penalty_columns(axa, a, best_tool)
penalty_columns(axc, b, lambda ax, i, t: (best_tool(ax, i, t, 0.12), ax.plot(i - 0.12, G(b, "unconditioned scVI", t), "x", color="black", ms=5, mew=1.1, zorder=4)))
for ax in (axa, axc):
    ax.set_ylabel("selection score minus\nconditioned scVI's")
    pass
axa.set_title("penalties added to conditioned scVI", fontsize=9, loc="left"); axc.set_title("penalties added to unconditioned scVI", fontsize=9, loc="left")

def counts(ax, d, rows, gap_after):
    cnt = [int((d[d.method == m].S_minus_conditioned_scvi > 0).sum()) for m in rows]
    gaps = [gap_after] if isinstance(gap_after, int) else gap_after
    y = np.arange(len(rows)) + np.array([0.6 * sum(i >= g for g in gaps) for i in range(len(rows))])
    ax.barh(y, cnt, color=[ARM_COLOR[PEN[m]] if m in PEN else ("black" if m == "unconditioned scVI" else "#9a9a9a") for m in rows], height=0.7)
    ax.set_yticks(y, [m.replace(" (tuned)", "").replace(" (default)", "") for m in rows])
    ax.set_ylim(y.max() + 0.6, -0.6); ax.set_xlim(0, 6); ax.set_xticks(range(7))
    ax.set_xlabel("tasks above\nconditioned scVI")
    ax.tick_params(axis="y", length=0); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    return dict(zip(rows, cnt))
rows_top = list(PEN) + ["scvi-tools adversary", "Harmony, 50 PCs (default)", "Harmony, 10 dims (tuned)", "Scanorama, 100 dims (default)",
                        "Scanorama, 10 dims (tuned)", "sysVI, 10 dims (tuned)", "PCA, 50 dims", "PCA, 10 dims"]
ct = counts(axb, a, rows_top, 6)
bt = pd.concat([b, a[a.method.isin(rows_top[6:])]])                    # tools have no decoder: same fits as panel b
cb = counts(axd, bt, ["unconditioned scVI"] + list(PEN) + rows_top[6:], [1, 7])
for ax, l in ((axa, "a"), (axc, "c")): letter(ax, l)
for ax, l in ((axb, "b"), (axd, "d")): ax.text(-1.25, 1.02, l, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")
h = pen_handles + [Line2D([], [], color="#888888", lw=0.8, label="conditioned scVI (zero)"),
                   Line2D([], [], color="black", marker="x", ms=5, mew=1.1, ls="none", label="unconditioned scVI")]
h += [Line2D([], [], color="#9a9a9a", marker="D", mec="black", mew=0.5, ms=5.2, ls="none", label="best standard tool")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5, fontsize=8, frameon=False, handletextpad=0.2, columnspacing=0.9)
bad = check_and_save(fig, "fig_scores", exts=("png", "pdf")); assert not bad, bad
print("top", ct); print("bottom", cb)
