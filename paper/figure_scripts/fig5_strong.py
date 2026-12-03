"""Main Figure 5, strong settings (batch-conditioned decoder, all eight tasks): what the penalties reach and what reaching costs.
a. How far can each penalty push batch removal? Highest batch score over all fitted strengths minus conditioned scVI's, one dot per task,
   bar = median over the eight tasks.
b. What does going far cost? For the three penalties that reach far (pooled critic, reference critic, JS discriminator): on each task,
   the most biology each keeps at or beyond the highest batch score all three reach, minus conditioned scVI's biology.
Reads figure_data/curves.csv only (rows with n_fail > 0 are seed means of the remaining seeds and are used); writes
figure_data/fig5_strong_points.csv (every value drawn; todo_selection.strong_points). The dots of each bar are jittered
horizontally with a fixed seed (default_rng(0)); the jitter carries no information.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from todo_selection import STRONG, TASKS, strong_points

apply_style()
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9, "axes.titlesize": 9})
LBL = ARM_LABEL
cv = pd.read_csv(DATA / "curves.csv"); cv = cv[(cv.cond == 1) & cv.task.isin(TASKS)]
assert set(cv.task) == set(TASKS), ("missing tasks", set(TASKS) - set(cv.task))
assert all(set(cv[cv.task == t].arm) >= set(ARMS) for t in TASKS), "a penalty is missing on a task"
assert cv[["lam", "B", "C"]].notna().all().all(), "NaN in curves.csv"
d = strong_points(cv); assert d.value.notna().all(), "NaN value in the strong-settings table"
d.to_csv(DATA / "fig5_strong_points.csv", index=False)
orderA = d[d.panel == "a"].groupby("arm").value.median().sort_values(ascending=False).index.tolist()
rng = np.random.default_rng(0)

# ---- A: bars + dots ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[6, 3.4], wspace=0.35))
for ax, panel, arms in ((ax1, "a", orderA), (ax2, "b", STRONG)):
    for i, a in enumerate(arms):
        e = d[(d.panel == panel) & (d.arm == a)]
        ax.bar(i, e.value.median(), width=0.7, color=ARM_COLOR[a], alpha=0.85, zorder=2)
        ax.plot(i + rng.uniform(-0.18, 0.18, len(e)), e.value, "o", ms=3.4, color="white", mec="#333333", mew=0.6, zorder=3, ls="none")
    ax.axhline(0, color="#666666", lw=0.7)
    ax.set_xticks(range(len(arms)), [LBL[a].replace(" ", "\n", 1) for a in arms], fontsize=7.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.tick_params(axis="x", length=0)
ax1.set_ylabel("highest batch score\nminus conditioned scVI's")
ax2.set_ylabel("biology score\nminus conditioned scVI's")
for ax, L in ((ax1, "a"), (ax2, "b")): ax.text(-0.18 if ax is ax1 else -0.38, 1.04, L, transform=ax.transAxes, fontsize=11, fontweight="bold")
fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.2)
bad = check_and_save(fig, "fig5_strong", exts=("png", "pdf")); assert not bad, bad

