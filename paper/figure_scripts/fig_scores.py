"""Main Figure 6, selection scores (file fig_scores.py / fig_scores.png): one small panel per task (eight, shared x axis), one labelled row per method.
Selection score S = 0.4 x batch score + 0.6 x biology score (scIB's weights, unscaled means over the fits used); x = S minus conditioned scVI's S.
Rows: unconditioned scVI (black cross); the six penalties at the strength with the highest S on that task and decoder (filled circle =
penalty + batch-conditioned decoder, open circle = penalty + unconditioned decoder, joined by a line); the eight tools (grey diamonds:
the scvi-tools adversary, Harmony at its default 50 PCs and at its best 10-dimension setting, Scanorama at its default 100 dimensions and
at its best 10-dimension setting, sysVI at its best 10-dimension setting, PCA with 50 and 10 dimensions), which do not depend on the
decoder; and scANVI (purple triangle; it uses the cell-type labels). Points outside -0.2 to 0.1 are drawn as arrows at the panel edge
with the value printed.
Reads figure_data/metric_scores.csv through todo_selection (the selection logic shared with todo_numbers.py); writes
figure_data/fig_scores_points.csv (columns decoder, method, task, d: every value drawn).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D
import todo_selection as ts

apply_style()
q = ts.score_points(ts.selections(ts.seed_means(ts.load_fits(DATA))))
assert q.d.notna().all() and len(q) == 184, "NaN or missing rows in the score table"
q.to_csv(DATA / "fig_scores_points.csv", index=False)

C, U = ts.COND_LABEL[1], ts.COND_LABEL[0]
PEN = [ts.PEN_LABEL[a] for a in ARMS]
COL = {ts.PEN_LABEL[a]: ARM_COLOR[a] for a in ARMS}
TOOLS = [v[0] for k, v in ts.TOOLS.items() if k != "scanvi"]
SCANVI_COLOR = "#6a3d9a"
LO, HI, TICKS = -0.2, 0.1, [-0.1, 0]
g = lambda method, dec, t: q[(q.method == method) & (q.decoder == dec) & (q.task == t)].d.iloc[0]

rows = ["unconditioned scVI"] + PEN + TOOLS + ["scANVI"]
ypos, y = {}, 0.0
for r in rows:
    y += 0.6 if r in ("JS discriminator", "scvi-tools adversary", "scANVI") else 0   # gaps between the three groups of rows
    ypos[r] = y
    y += 1

fig, axs = plt.subplots(1, 8, figsize=(7.2, 4.3), sharey=True, gridspec_kw={"wspace": 0.14})


def point(ax, x, yy, **k):
    """Draw a point, or an arrow at the panel edge with the value when x lies outside LO..HI; return the x drawn."""
    if LO <= x <= HI:
        ax.plot(x, yy, ls="", **k)
        return x
    low = x < LO
    xe = LO + 0.004 if low else HI - 0.004
    ax.annotate("", xy=(xe + (-0.012 if low else 0.012), yy), xytext=(xe, yy),
                arrowprops=dict(arrowstyle="-|>", color=k.get("mec", k.get("color", "k")), lw=0.9, mutation_scale=6))
    ax.text(xe + (0.006 if low else -0.006), yy - 0.42, f"{x:+.2f}".replace("-", "−"), fontsize=5,
            ha="left" if low else "right", va="center", color="0.25")
    return xe


for ax, t in zip(axs, ALL_TASKS):
    ax.axvline(0, color="0.5", lw=0.8, zorder=1)
    point(ax, g("unconditioned scVI", U, t), ypos["unconditioned scVI"], marker="x", color="k", ms=5, mew=1.3)
    for m in PEN:
        a, b = g(m, C, t), g(m, U, t)
        ax.plot(np.clip([a, b], LO, HI), [ypos[m]] * 2, color=COL[m], lw=1.0, alpha=0.6, zorder=2)
        point(ax, a, ypos[m], marker="o", color=COL[m], ms=4.2, zorder=3)
        point(ax, b, ypos[m], marker="o", mfc="white", mec=COL[m], mew=1.1, ms=4.2, zorder=3)
    for m in TOOLS:
        point(ax, g(m, C, t), ypos[m], marker="D", color="0.55", ms=3.4, zorder=3)
    point(ax, g("scANVI", C, t), ypos["scANVI"], marker="^", color=SCANVI_COLOR, mec=SCANVI_COLOR, ms=4.8, zorder=3)
    ax.set_title(TASK_LABEL[t].replace("human-mouse immune", "human–mouse\nimmune"), fontsize=7, loc="left")
    ax.set_xlim(LO - 0.02, HI + 0.02)
    ax.set_xticks(TICKS, ["0" if v == 0 else f"{v:g}".replace("-", "−") for v in TICKS])
    ax.set_xticks([v for v in np.arange(-0.4, 0.3, 0.1) if LO - 1e-9 <= v <= HI + 1e-9 and all(abs(v - s) > 1e-9 for s in TICKS)], minor=True)
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ax is not axs[0]:
        ax.spines["left"].set_visible(False)

label = lambda r: {"scANVI": "scANVI (uses cell-type labels)"}.get(r, r.replace(" (default)", "").replace(" (tuned)", ""))
axs[0].set_yticks([ypos[r] for r in rows], [label(r) for r in rows])
axs[0].invert_yaxis()
for tick in axs[0].get_yticklabels():
    if tick.get_text() in COL:
        tick.set_color(COL[tick.get_text()])
    if tick.get_text().startswith("scANVI"):
        tick.set_color(SCANVI_COLOR)
fig.subplots_adjust(left=0.2, bottom=0.17, top=0.92, right=0.99)
fig.text(0.595, 0.075, "selection score minus conditioned scVI’s", ha="center", fontsize=8)
handles = [Line2D([], [], marker="o", ls="", color="0.3", ms=4.2, label="penalty + conditioned scVI"),
           Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=4.2, label="penalty + unconditioned scVI"),
           Line2D([], [], marker="x", ls="", color="k", ms=5, label="unconditioned scVI"),
           Line2D([], [], marker="D", ls="", color="0.55", ms=3.4, label="other tool"),
           Line2D([], [], marker="^", ls="", color=SCANVI_COLOR, ms=4.8, label="scANVI"),
           Line2D([], [], color="0.5", lw=0.8, label="conditioned scVI (zero)")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.58, -0.06),
           handletextpad=0.3, columnspacing=1.0)
bad = check_and_save(fig, "fig_scores", exts=("png", "pdf")); assert not bad, bad
