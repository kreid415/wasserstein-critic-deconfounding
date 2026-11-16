"""Main Figure 5 (file figS7.py / figS7.png, the name kept from Pass 24; main Figure 3 before Pass 40): biology kept by each
penalty at matched batch removal b*, relative to plain scVI with the same decoder, one panel per decoder, one dot per ranked real
task, with a bar of plus and minus one leave-one-seed-out standard error of the penalty's reading (ranking_pairs.csv loso_se).
Pass 40: the strongest-setting dots moved to main Figure 7 (fig3.py), so this figure carries one result.
Reads figure_data/curves.csv (plain scVI's biology, strength 0) and figure_data/ranking_pairs.csv (biology at b*, loso_se).
Writes figure_data/figS7_points.csv with every value drawn."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D

apply_style()
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8.5, "axes.labelsize": 9, "axes.titlesize": 9})   # Pass 40: larger text
cv = pd.read_csv(DATA / "curves.csv")
rp = pd.read_csv(DATA / "ranking_pairs.csv")
cv, rp = cv[cv.task.isin(REAL_TASKS)], rp[rp.task.isin(REAL_TASKS)]
assert cv.n_fail.sum() == 0
plain = cv[cv.lam == 0].groupby(["task", "cond"]).C.first()
rp = rp[rp["rank"].notna()].assign(d=lambda x: [r.bio_at_bstar - plain[(r.task, r.cond)] for r in x.itertuples()])
assert rp.loso_se.notna().all() and (rp.loso_se >= 0).all()
OFF = dict(zip(REAL_TASKS, np.linspace(-0.27, 0.27, len(REAL_TASKS))))

fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.0), sharey=True, sharex=True,
                         gridspec_kw=dict(wspace=0.08, left=0.17, right=0.99, top=0.83, bottom=0.17))
rows = []
for ax, c in zip(axes, COND_ORDER):
    ax.axvline(0, color="#999999", lw=0.7, zorder=1)
    for i, a in enumerate(ARMS):
        b = rp[(rp.cond == c) & (rp.arm == a)]
        assert len(b) in (5, 6)
        for r in b.itertuples():
            y = i + OFF[r.task]
            ax.plot([r.d - r.loso_se, r.d + r.loso_se], [y, y], color=ARM_COLOR[a], lw=0.9, alpha=0.6, zorder=2)
            ax.plot(r.d, y, "o", ms=3.8, color=ARM_COLOR[a], mec="white", mew=0.3, zorder=3)
            rows.append(dict(cond=c, arm=a, task=r.task, biology_minus_plain=r.d, loso_se=r.loso_se))
        if i: ax.axhline(i - .5, color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_ylim(5.5, -0.5); ax.set_yticks(range(6)); ax.set_yticklabels([ARM_LABEL[a] for a in ARMS])
    ax.set_title(f"{COND_LABEL[c]} ({rp[rp.cond == c].task.nunique()} ranked tasks)", loc="left", pad=3)
    ax.set_xlabel("biology at $b^{*}$ minus plain scVI's")
    ax.spines["left"].set_visible(False); ax.tick_params(left=False)
    ax.margins(x=0.04)
for k, ax in enumerate(axes):
    fig.text(ax.get_position().x0 - (0.16 if k == 0 else 0.02), 0.93, "ab"[k], fontsize=10, fontweight="bold", va="bottom")
pd.DataFrame(rows).to_csv(DATA / "figS7_points.csv", index=False)
check_and_save(fig, "figS7")
print(rp.groupby("cond").d.agg(["min", "max", "median"]).round(3).to_dict(), "loso_se max", round(rp.loso_se.max(), 4))
