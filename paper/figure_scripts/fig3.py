"""Main Figure 7 (file fig3.py / fig3.png; main Figure 4 before Pass 40): how the penalties behave when run strongly.
(a, b) Biology at each penalty's strongest fitted setting minus plain scVI's with the same decoder, one dot per real task (all six),
batch-conditioned (a) and unconditioned (b) decoder; these dots were the open dots of the former Figure 3 (figS7.py) until Pass 40.
(c, d) Each penalty's Pareto frontier: median over the ranked real tasks of the best biology reachable, minus plain scVI's, at batch
removal x or beyond, with x = (B - b0) / (b_common - b0) (0 = plain scVI, 0.5 = b*, 1 = the highest batch score every penalty
reaches); the low-signal immune pair is excluded. Reads figure_data/curves.csv (a, b) and figure_data/pareto_frontier_median.csv
(c, d; written by paper/tools/pareto_frontier.py). Writes figure_data/fig3_strongest_points.csv (the dots of a, b)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D

HEIGHT = 5.6
apply_style()
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8.5, "axes.labelsize": 9, "axes.titlesize": 9})   # Pass 40: larger text
cv = pd.read_csv(DATA / "curves.csv"); cv = cv[cv.task.isin(REAL_TASKS)]
assert cv.n_fail.sum() == 0
plain = cv[cv.lam == 0].groupby(["task", "cond"]).C.first()
st = cv[cv.lam > 0].sort_values("lam").groupby(["task", "cond", "arm"]).tail(1)
st = st.assign(d=[r.C - plain[(r.task, r.cond)] for r in st.itertuples()])
med = pd.read_csv(DATA / "pareto_frontier_median.csv")
n_tasks = med.groupby("cond").n_tasks.max()
assert dict(n_tasks) == {0: 6, 1: 5}
OFF = dict(zip(REAL_TASKS, np.linspace(-0.27, 0.27, len(REAL_TASKS))))

fig = plt.figure(figsize=(WIDTH_IN, HEIGHT))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.62, wspace=0.12, left=0.17, right=0.99, top=0.9, bottom=0.17)
top = [fig.add_subplot(gs[0, 0])]; top.append(fig.add_subplot(gs[0, 1], sharey=top[0], sharex=top[0]))
bot = [fig.add_subplot(gs[1, 0])]; bot.append(fig.add_subplot(gs[1, 1], sharey=bot[0], sharex=bot[0]))
for ax, c in zip(top, COND_ORDER):
    ax.axvline(0, color="#999999", lw=0.7, zorder=1)
    for i, a in enumerate(ARMS):
        s = st[(st.cond == c) & (st.arm == a)]
        assert len(s) == 6
        ax.plot(s.d, [i + OFF[t] for t in s.task], "o", ms=3.8, color=ARM_COLOR[a], mec="white", mew=0.3, ls="none", zorder=3)
        if i: ax.axhline(i - .5, color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_ylim(5.5, -0.5); ax.set_yticks(range(6)); ax.set_yticklabels([ARM_LABEL[a] for a in ARMS])
    ax.set_title(f"{COND_LABEL[c].replace(' decoder', '')}: strongest setting", loc="left", pad=3)
    ax.set_xlabel("biology minus plain scVI's")
    ax.spines["left"].set_visible(False); ax.tick_params(left=False)
top[1].tick_params(labelleft=False)
for ax, c in zip(bot, COND_ORDER):
    for a in ARMS:
        m = med[(med.cond == c) & (med.arm == a)]
        ax.plot(m.x, m["median"], color=ARM_COLOR[a], lw=1.5, drawstyle="steps-post")
    ax.axhline(0, color="#999999", lw=0.6, zorder=0)
    ax.axvline(0.5, color="#444444", ls="--", lw=0.7, zorder=0)
    ax.text(0.515, 0.97, r"$b^{*}$", transform=ax.get_xaxis_transform(), fontsize=8.5, va="top", color="#444444")
    ax.set_xlim(0, 1)
    ax.set_title(f"{COND_LABEL[c].replace(' decoder', '')}: Pareto frontier ({n_tasks[c]} tasks)", loc="left", pad=3)
    ax.set_xlabel("batch removal, scaled per task")
bot[0].set_ylabel("best biology reachable\nminus plain scVI's (median)")
bot[1].tick_params(labelleft=False)
for L, ax in zip("abcd", top + bot):
    p = ax.get_position()
    fig.text(p.x0 - (0.16 if ax in (top[0], bot[0]) else 0.02), p.y1 + 0.12 / HEIGHT, L, fontsize=10, fontweight="bold")
fig.legend(handles=[Line2D([], [], color=ARM_COLOR[a], lw=1.8, label=ARM_LABEL[a]) for a in ARMS],
           loc="lower center", ncol=6, bbox_to_anchor=(0.55, 0.0), frameon=False, fontsize=8)
st[["cond", "arm", "task", "lam", "C", "d"]].rename(columns={"C": "biology", "d": "biology_minus_plain"}).sort_values(
    ["cond", "arm", "task"]).to_csv(DATA / "fig3_strongest_points.csv", index=False)
check_and_save(fig, "fig3")
print(st.groupby("cond").d.agg(["min", "max"]).round(3).to_dict())
