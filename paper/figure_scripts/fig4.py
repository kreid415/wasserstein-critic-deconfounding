"""Main Figure 4, what the penalties add and what they cost (file fig4.py / fig4.png).
a. Median change in batch score (x) and biology score (y) from conditioned scVI over the eight tasks, batch-conditioned decoder: each
   penalty at the strength with the highest selection score on that task (coloured circles), five tools (grey shapes; sysVI at its best
   10-dimension setting). Reads figure_data/metric_scores.csv through todo_selection; writes figure_data/fig4_points.csv (columns
   method, task, B, C, dB, dC; the conditioned scVI rows have dB = dC = 0).
b. Training time relative to conditioned scVI, log scale, one row per method, one dot per task and a bar at the median over the tasks.
   Reads figure_data/training_time.csv (written by paper/tools/todo_numbers.py from fit_times.csv).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D
import todo_selection as ts

apply_style()
f4 = ts.placement_points(ts.selections(ts.seed_means(ts.load_fits(DATA))))
assert f4[["B", "C", "dB", "dC"]].notna().all().all() and len(f4) == 12 * 8, "NaN or missing rows in the placement table"
f4.to_csv(DATA / "fig4_points.csv", index=False)
tt = pd.read_csv(DATA / "training_time.csv")
TIME_ROWS = ["discriminator", "mmd", "sinkhorn", "pooled", "reference", "barycenter", "scvi_adv", "sysvi", "scanvi"]
assert set(tt.task) == set(ALL_TASKS) and set(TIME_ROWS) | {"none"} == set(tt.method), "task or method missing from training_time.csv"
assert np.isfinite(tt.ratio).all() and (tt.ratio > 0).all(), "bad ratio in training_time.csv"

PEN = {ts.PEN_LABEL[a]: a for a in ARMS}
COL = {ts.PEN_LABEL[a]: ARM_COLOR[a] for a in ARMS}
MARKER = {"scvi-tools adversary": "P", "Harmony, 50 PCs": "s", "Scanorama, 100 dims": "^", "sysVI": "D", "PCA, 50 dims": "v"}
SCANVI_COLOR = "#6a3d9a"
ROW_LABEL = {**ts.PEN_LABEL, "scvi_adv": "scvi-tools adversary", "sysvi": "sysVI", "scanvi": "scANVI"}
med = f4[f4.method != "conditioned scVI"].groupby("method")[["dB", "dC"]].median()
assert set(med.index) == set(COL) | set(MARKER), "a method is missing from the placement table"

fig = plt.figure(figsize=(7.0, 3.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.75, left=0.1, right=0.98, bottom=0.16, top=0.9)

ax = fig.add_subplot(gs[0])
ax.axhline(0, color="0.75", lw=0.8, zorder=0)
ax.axvline(0, color="0.75", lw=0.8, zorder=0)
ax.plot(0, 0, "*", color="k", ms=13, zorder=5, label="conditioned scVI")
for m in list(COL) + list(MARKER):
    if m in COL:
        ax.plot(med.at[m, "dB"], med.at[m, "dC"], "o", color=COL[m], mec="k", mew=0.6, ms=8, zorder=4, label=m, ls="")
    else:
        ax.plot(med.at[m, "dB"], med.at[m, "dC"], MARKER[m], color="0.5", mec="k", mew=0.6, ms=7, zorder=3, label=m, ls="")
ax.margins(0.08)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_xlabel("batch score minus conditioned scVI’s")
ax.set_ylabel("biology score minus\nconditioned scVI’s")
ax.set_title("what the penalty adds (median over the eight tasks)", loc="left", fontsize=7.5)
ax.text(-0.2, 1.04, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)

bx = fig.add_subplot(gs[1])
R = tt.pivot(index="method", columns="task", values="ratio").loc[TIME_ROWS, ALL_TASKS]
for i, m in enumerate(TIME_ROWS):
    c = ARM_COLOR.get(m, SCANVI_COLOR if m == "scanvi" else "0.5")
    bx.plot(R.loc[m], [i] * len(ALL_TASKS), "o", color=c, ms=3, alpha=0.55, mec="none")
    bx.plot(R.loc[m].median(), i, "|", color=c, ms=11, mew=2.2)
bx.axvline(1, color="0.5", lw=0.8)
bx.set_xscale("log")
lo, hi = R.values.min() / 1.15, R.values.max() * 1.15
ticks = [v for v in (0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= v <= hi]
bx.set_xlim(lo, hi)
bx.set_xticks(ticks, [f"{v:g}×" for v in ticks])
bx.set_yticks(range(len(TIME_ROWS)), [ROW_LABEL[m] for m in TIME_ROWS], fontsize=7)
bx.invert_yaxis()
for tick, m in zip(bx.get_yticklabels(), TIME_ROWS):
    tick.set_color(ARM_COLOR.get(m, SCANVI_COLOR if m == "scanvi" else "k"))
bx.axhline(5.5, color="0.85", lw=0.8)
bx.set_xlabel("training time relative to\nconditioned scVI (log scale)")
bx.set_title("what it costs", loc="left", fontsize=7.5)
bx.spines["top"].set_visible(False)
bx.spines["right"].set_visible(False)
bx.text(-0.62, 1.04, "b", transform=bx.transAxes, fontweight="bold", fontsize=10)

handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.06, -0.2), ncol=4, frameon=False, fontsize=6.3,
           handletextpad=0.3, columnspacing=0.9)
bad = check_and_save(fig, "fig4", exts=("png", "pdf")); assert not bad, bad
