"""Figure 6 (Pass 39, 2026-11-16): selection score of every penalty and method on every real task.

Cell text: the selection score S = 0.4 x batch score + 0.6 x biology score (scIB's weights, unscaled means), read at
the strength or setting chosen on the other task families (figure_data/transfer_strength.csv: penalties, Harmony,
Scanorama, sysVI) or at the fixed setting (figure_data/single_methods.csv: plain scVI none|0|10, scVI adversary
scvi_adv|0|10, scANVI scanvi|0|10, PCA pca|0|10). These are the values of Supplementary Table S14 (batch-conditioned)
and Supplementary Table S7 (unconditioned); their batch and biology parts are Figure 7 (fig4.py).
Cell colour: S minus plain scVI's S on the same task, plain scVI with the same decoder for the penalties and
batch-conditioned plain scVI for the tools (as in the text). Panel a, batch-conditioned decoder, with the tools;
panel b, unconditioned decoder (penalties only; the tools do not depend on the decoder).
Writes figure_data/fig_scores_points.csv with every value drawn.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.colors import TwoSlopeNorm

apply_style()
VLIM = 0.06                                           # colour limit for S - plain scVI; larger differences are clipped
ts = pd.read_csv(DATA / "transfer_strength.csv"); ts = ts[ts.task.isin(REAL_TASKS)]
sm = pd.read_csv(DATA / "single_methods.csv"); sm = sm[sm.task.isin(REAL_TASKS)]
assert (ts.S - (0.4 * ts.B + 0.6 * ts.C)).abs().max() < 1e-12 and (sm.S - (0.4 * sm.B + 0.6 * sm.C)).abs().max() < 1e-12

TOOLS_TS = [("scvi_adv", "scvi-tools adversary"), ("harmony", "Harmony"), ("scanorama", "Scanorama"), ("sysvi", "sysVI"),
            ("scanvi", "scANVI (labels)"), ("pca", "PCA")]
SM_NAME = {"none": "none|0|10", "scvi_adv": "scvi_adv|0|10", "scanvi": "scanvi|0|10", "pca": "pca|0|10"}


def score(key, t, c):
    if key in SM_NAME:
        r = sm[(sm.name == SM_NAME[key]) & (sm.task == t) & (sm.cond == c)]
    else:
        r = ts[(ts.family == key) & (ts.task == t) & (ts.cond == c)]
    assert len(r) == 1, (key, t, c, len(r))
    return float(r.S.iloc[0])


rows_out = []
def table(c, with_tools):
    keys = [("none", "plain scVI")] + [(a, ARM_LABEL[a]) for a in ARMS] + (TOOLS_TS if with_tools else [])
    S = np.array([[score(k, t, c if k in ARMS or k == "none" else 1) for t in REAL_TASKS] for k, _ in keys])
    D = S - S[0]
    for (k, lab), s_row, d_row in zip(keys, S, D):
        for t, s, d in zip(REAL_TASKS, s_row, d_row):
            rows_out.append(dict(decoder=COND_LABEL[c], method=lab, task=t, S=s, S_minus_plain_scvi=d))
    return keys, S, D


cmap = plt.get_cmap("RdBu")
norm = TwoSlopeNorm(vcenter=0, vmin=-VLIM, vmax=VLIM)
fig = plt.figure(figsize=(WIDTH_IN, 2.7))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.36, left=0.15, right=0.91, top=0.86, bottom=0.01)
TWO_LINE = {"atac_small": "ATAC\nsmall", "atac_large": "ATAC\nlarge", "immune_hum_mou": "human-\nmouse\nimmune"}
for n, (c, tools) in enumerate([(1, True), (0, False)]):
    keys, S, D = table(c, tools)
    nr = len(keys)
    ax = fig.add_subplot(gs[0, n])
    col = cmap(norm(np.clip(D, -VLIM, VLIM)))
    col[0] = mpl.colors.to_rgba("#f2f2f2")             # plain scVI: the reference row
    ax.imshow(col, aspect="auto", interpolation="nearest", extent=(-0.5, len(REAL_TASKS) - 0.5, nr - 0.5, -0.5))
    for i in range(nr):
        for j in range(len(REAL_TASKS)):
            dark = i > 0 and abs(D[i, j]) > 0.6 * VLIM
            ax.text(j, i, f"{S[i, j]:.3f}", ha="center", va="center", fontsize=6,
                    color="white" if dark else "black", fontweight="bold" if i == 0 else "normal")
    ax.axhline(0.5, color="black", lw=0.8)
    if tools:
        ax.axhline(len(ARMS) + 0.5, color="black", lw=0.8)
    ax.set_yticks(range(nr)); ax.set_yticklabels([lab for _, lab in keys])
    for k_, tl in zip(keys, ax.get_yticklabels()):
        if k_[0] in ARMS:
            tl.set_color(ARM_COLOR[k_[0]])
    ax.set_xticks(range(len(REAL_TASKS)))
    ax.set_xticklabels([TWO_LINE.get(t, TASK_LABEL[t]) for t in REAL_TASKS], fontsize=6, linespacing=1.0)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(COND_LABEL[c], labelpad=5)
    if n == 1:
        ax.set_position([ax.get_position().x0, ax.get_position().y1 - ax.get_position().height * nr / 13,
                         ax.get_position().width, ax.get_position().height * nr / 13])
for n, ax in enumerate(fig.axes[:2]):
    fig.text(ax.get_position().x0 - 0.01, 0.985, "ab"[n], fontsize=10, fontweight="bold", ha="right", va="top")
cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
cb.set_label("selection score minus plain scVI", fontsize=6.5); cb.ax.tick_params(labelsize=6)
cb.outline.set_linewidth(0.4)
pd.DataFrame(rows_out).to_csv(DATA / "fig_scores_points.csv", index=False)
check_and_save(fig, "fig_scores")
