"""Supplementary figure, the values behind Figure 4a (file figS_value_grids.py / figS_value_grids.png): two grids of change from conditioned scVI,
(a) batch score, (b) biology score. Rows: the six penalties (at the strength with the highest selection score on each task) and five
tools; columns: the eight tasks. Each cell prints its value to three decimals; the colour (RdBu) is clipped at +-0.1 and has the same
scale in both grids. Reads figure_data/fig4_points.csv (written by fig4.py); writes no table.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *

apply_style()
f4 = pd.read_csv(DATA / "fig4_points.csv")
ROWS = [m for m in f4.method.unique() if m != "conditioned scVI"]
assert len(ROWS) == 11 and set(f4.task) == set(ALL_TASKS) and f4[["dB", "dC"]].notna().all().all(), "unexpected fig4_points.csv"
COL = {ARM_LABEL[a]: ARM_COLOR[a] for a in ARMS}
CLIP = 0.1
norm = mpl.colors.TwoSlopeNorm(vcenter=0, vmin=-CLIP, vmax=CLIP)
fig = plt.figure(figsize=(7.0, 4.1))
grid = fig.add_gridspec(1, 2, wspace=0.06, left=0.17, right=0.99, top=0.73, bottom=0.09)
for k, (col, title) in enumerate((("dB", "batch score minus conditioned scVI’s"), ("dC", "biology score minus conditioned scVI’s"))):
    ax = fig.add_subplot(grid[k])
    M = f4.pivot(index="method", columns="task", values=col).loc[ROWS, ALL_TASKS].to_numpy()
    ax.imshow(np.clip(M, -CLIP, CLIP), cmap="RdBu", norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            text = "0.000" if abs(M[i, j]) < 0.0005 else f"{M[i, j]:+.3f}".replace("-", "−")
            ax.text(j, i, text, ha="center", va="center", fontsize=4.9, color="white" if abs(M[i, j]) > 0.07 else "k")
    ax.set_xticks(range(len(ALL_TASKS)), [TASK_LABEL[t] for t in ALL_TASKS], fontsize=6.5, rotation=90)   # vertical: full names fit the narrow columns
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS)), ROWS if k == 0 else [], fontsize=6.5)
    for tick in ax.get_yticklabels():
        tick.set_color(COL.get(tick.get_text(), "k"))
    ax.axhline(len(ARMS) - 0.5, color="white", lw=2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(title, fontsize=7)
    fig.text(0.01 if k == 0 else ax.get_position().x0 - 0.015, 0.96, "ab"[k], fontweight="bold", fontsize=10)
bad = check_and_save(fig, "figS_value_grids", exts=("png", "pdf")); assert not bad, bad
