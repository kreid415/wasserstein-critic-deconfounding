"""Main score figure (file fig_scores.py / fig_scores.png; Pass 39, rewritten Pass 40 for the tuned frame): selection score of
every penalty and method on every real task.

Cell text: the selection score S = 0.4 x batch score + 0.6 x biology score (scIB's weights, unscaled means over seeds).
Penalties: at the strength that gives the highest S on that task and decoder (figure_data/transfer_strength.csv best_S, the
best of the fitted strengths above 0; checked against curves.csv by test_fig_scores.py). Harmony, Scanorama and sysVI at 10
dimensions: at their best setting on that task (transfer_strength.csv best_S over the 10-dimension grid). Fixed settings
(figure_data/single_methods.csv): plain scVI none|0|10, scvi-tools adversary scvi_adv|0|10, Harmony at its default 50 PCs
harmony|2|50, Scanorama at its default 100 dimensions scanorama|20|100, PCA pca|0|10 and pca|0|50. scANVI is not shown (Pass 40).
Cell colour: S minus batch-conditioned plain scVI's S on the same task in both panels, so panel b shows what dropping the
batch label costs. Panel a: batch-conditioned decoder and the tools (which do not depend on the decoder). Panel b:
unconditioned decoder, with plain scVI without the label and the six penalties.
Writes figure_data/fig_scores_points.csv with every value drawn.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.colors import TwoSlopeNorm

apply_style()
VLIM = 0.06                                           # colour limit for S - plain scVI; larger differences are clipped
FS_CELL, FS_TICK = 6.5, 7.5
ts = pd.read_csv(DATA / "transfer_strength.csv"); ts = ts[ts.task.isin(REAL_TASKS)]
sm = pd.read_csv(DATA / "single_methods.csv"); sm = sm[sm.task.isin(REAL_TASKS)]
assert (sm.S - (0.4 * sm.B + 0.6 * sm.C)).abs().max() < 1e-12
assert (ts.best_S - (0.4 * ts.best_B + 0.6 * ts.best_C)).abs().max() < 1e-12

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
    1: [("fixed", "none|0|10", 1, "plain scVI")] + [("tuned", a, 1, ARM_LABEL[a]) for a in ARMS] + [(k, n, 1, l) for k, n, l in TOOLS],
    0: [("fixed", "none|0|10", 1, "plain scVI, with label"), ("fixed", "none|0|10", 0, "plain scVI, no label")]
       + [("tuned", a, 0, ARM_LABEL[a]) for a in ARMS],
}
rows_out = []
cmap = plt.get_cmap("RdBu")
norm = TwoSlopeNorm(vcenter=0, vmin=-VLIM, vmax=VLIM)
H = 3.75
SHORT = {"immune_hum_mou": "human-mouse"}
fig = plt.figure(figsize=(WIDTH_IN, H))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.62, left=0.205, right=0.90, top=0.83, bottom=0.01)
NR_A = len(PANELS[1])
for n, c in enumerate([1, 0]):
    keys = PANELS[c]; nr = len(keys)
    S = np.array([[score(k, key, t, cc) for t in REAL_TASKS] for k, key, cc, _ in keys]); D = S - ref
    for (k, key, cc, lab), s_row, d_row in zip(keys, S, D):
        for t, s, d in zip(REAL_TASKS, s_row, d_row):
            rows_out.append(dict(panel="ab"[n], decoder=COND_LABEL[cc], method=lab, setting=k,
                                 task=t, S=s, S_minus_cond_plain_scvi=d))
    ax = fig.add_subplot(gs[0, n])
    col = cmap(norm(np.clip(D, -VLIM, VLIM)))
    col[0] = mpl.colors.to_rgba("#f2f2f2")             # batch-conditioned plain scVI: the reference row
    ax.imshow(col, aspect="auto", interpolation="nearest", extent=(-0.5, len(REAL_TASKS) - 0.5, nr - 0.5, -0.5))
    for i in range(nr):
        for j in range(len(REAL_TASKS)):
            dark = i > 0 and abs(D[i, j]) > 0.6 * VLIM
            ax.text(j, i, f"{S[i, j]:.3f}", ha="center", va="center", fontsize=FS_CELL,
                    color="white" if dark else "black", fontweight="bold" if i == 0 else "normal")
    ax.axhline(0.5, color="black", lw=0.8)
    ax.axhline((len(ARMS) + 0.5) if c == 1 else 1.5, color="black", lw=0.8)
    ax.set_yticks(range(nr)); ax.set_yticklabels([k[3] for k in keys], fontsize=FS_TICK)
    for k_, tl in zip(keys, ax.get_yticklabels()):
        if k_[0] == "tuned" and k_[1] in ARMS:
            tl.set_color(ARM_COLOR[k_[1]])
    ax.set_xticks(range(len(REAL_TASKS)))
    ax.set_xticklabels([SHORT.get(t, TASK_LABEL[t]) for t in REAL_TASKS], fontsize=FS_TICK, rotation=40, ha="left", rotation_mode="anchor")
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if n == 1:                                          # same row height as panel a, top-aligned
        p = ax.get_position()
        ax.set_position([p.x0, p.y1 - p.height * nr / NR_A, p.width, p.height * nr / NR_A])
for n, ax in enumerate(fig.axes[:2]):
    fig.canvas.draw(); inv = fig.transFigure.inverted()
    y_top = max(inv.transform(t.get_window_extent().corners())[:, 1].max() for t in ax.get_xticklabels())
    x_left = min(inv.transform(t.get_window_extent().corners())[:, 0].min() for t in ax.get_yticklabels())
    fig.text(x_left, y_top + 0.02, "ab"[n], fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.text(x_left + 0.03, y_top + 0.02, COND_LABEL[[1, 0][n]], fontsize=8.5, ha="left", va="bottom")
cax = fig.add_axes([0.925, 0.25, 0.012, 0.5])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
cb.set_label("selection score minus\nbatch-conditioned plain scVI", fontsize=7); cb.ax.tick_params(labelsize=6.5)
cb.outline.set_linewidth(0.4)
pd.DataFrame(rows_out).to_csv(DATA / "fig_scores_points.csv", index=False)
check_and_save(fig, "fig_scores")
