"""Placement figure (file fig4.py / fig4.png; Pass 40 rewrite for the tuned frame), batch-conditioned decoder: batch against
biology score per real task (a-f, one panel per task) and the median change from plain scVI over the six tasks (g).
Penalties at the strength with the highest selection score on that task (figure_data/transfer_strength.csv best_B, best_C);
Harmony, Scanorama and sysVI at 10 dimensions at their best setting on that task (open markers, same file); fixed settings
from figure_data/single_methods.csv (plain scVI none|0|10, scvi-tools adversary scvi_adv|0|10, Harmony at its default 50 PCs
harmony|2|50, Scanorama at its default 100 dimensions scanorama|20|100, PCA pca|0|10 open and pca|0|50 filled). Default-size
settings are filled markers. scANVI is not shown (Pass 40). Writes figure_data/fig4_points.csv with every value drawn."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D

apply_style()
mpl.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8, "axes.titlesize": 8.5})
COND = 1
ts = pd.read_csv(DATA / "transfer_strength.csv"); ts = ts[(ts.cond == COND) & ts.task.isin(REAL_TASKS)]
sm = pd.read_csv(DATA / "single_methods.csv"); sm = sm[(sm.cond == COND) & sm.task.isin(REAL_TASKS)]
assert ts[["best_B", "best_C"]].notna().all().all()
# (key, source, marker, filled, label)
TOOLS = [("scvi_adv|0|10", "fixed", "o", False, "scvi-tools adversary"),
         ("harmony", "tuned", "s", False, "Harmony, 10 dims (tuned)"), ("harmony|2|50", "fixed", "s", True, "Harmony, 50 PCs (default)"),
         ("scanorama", "tuned", "D", False, "Scanorama, 10 dims (tuned)"), ("scanorama|20|100", "fixed", "D", True, "Scanorama, 100 dims (default)"),
         ("sysvi", "tuned", "^", False, "sysVI, 10 dims (tuned)"),
         ("pca|0|10", "fixed", "X", False, "PCA, 10 dims"), ("pca|0|50", "fixed", "X", True, "PCA, 50 dims")]
FILL = "#9a9a9a"


def point(key, source, t):
    if source == "fixed":
        r = sm[(sm.name == key) & (sm.task == t)]; assert len(r) == 1, (key, t); return float(r.B.iloc[0]), float(r.C.iloc[0])
    r = ts[(ts.family == key) & (ts.task == t)]; assert len(r) == 1, (key, t); return float(r.best_B.iloc[0]), float(r.best_C.iloc[0])


def tool_style(mk, filled):
    return dict(marker=mk, mfc=FILL if filled else "none", mec=GREY, ms=4.2, mew=0.9, ls="none")


rows = []
for t in REAL_TASKS:
    b0, c0 = point("none|0|10", "fixed", t)
    rows.append(dict(task=t, method="plain scVI", setting="fixed", B=b0, C=c0, dB=0.0, dC=0.0))
    for a in ARMS:
        b, c = point(a, "tuned", t); rows.append(dict(task=t, method=ARM_LABEL[a], setting="tuned", B=b, C=c, dB=b - b0, dC=c - c0))
    for key, src, _, _, lab in TOOLS:
        b, c = point(key, src, t); rows.append(dict(task=t, method=lab, setting=src, B=b, C=c, dB=b - b0, dC=c - c0))
pts = pd.DataFrame(rows)
med = pts.groupby("method", sort=False)[["dB", "dC"]].median()

fig = plt.figure(figsize=(WIDTH_IN, 4.6))
outer = fig.add_gridspec(1, 2, width_ratios=[3, 1.1], wspace=0.2, left=0.07, right=0.915, top=0.93, bottom=0.25)
gs = outer[0, 0].subgridspec(2, 3, wspace=0.34, hspace=0.5)
axes = []
for n, t in enumerate(REAL_TASKS):
    ax = fig.add_subplot(gs[n // 3, n % 3]); axes.append(ax)
    p = pts[pts.task == t].set_index("method")
    for a in ARMS:
        ax.plot(p.loc[ARM_LABEL[a], "B"], p.loc[ARM_LABEL[a], "C"], "o", color=ARM_COLOR[a], ms=3.6, mew=0, zorder=3)
    for _, _, mk, filled, lab in TOOLS:
        ax.plot(p.loc[lab, "B"], p.loc[lab, "C"], zorder=2, **tool_style(mk, filled))
    ax.plot(p.loc["plain scVI", "B"], p.loc["plain scVI", "C"], "*", color="black", ms=9, mec="white", mew=0.4, zorder=5)
    ax.set_title(TASK_LABEL[t], loc="left", pad=3)
    ax.margins(0.1); ax.locator_params(nbins=3)
    if n // 3 == 1: ax.set_xlabel("batch score")
    if n % 3 == 0: ax.set_ylabel("biology score")
ax = fig.add_subplot(outer[0, 1]); axes.append(ax)
ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=0); ax.axvline(0, color="#bbbbbb", lw=0.6, zorder=0)
for a in ARMS:
    ax.plot(*med.loc[ARM_LABEL[a]], "o", color=ARM_COLOR[a], ms=4.5, mew=0, zorder=3)
for _, _, mk, filled, lab in TOOLS:
    ax.plot(*med.loc[lab], zorder=2, **{**tool_style(mk, filled), "ms": 5.2})
ax.plot(0, 0, "*", color="black", ms=11, mec="white", mew=0.4, zorder=5)
ax.set_title("median over 6 tasks", loc="left", pad=3)
ax.set_xlabel("batch score\nminus plain scVI's"); ax.set_ylabel("biology score\nminus plain scVI's")
ax.margins(0.12); ax.locator_params(nbins=4)
ax.yaxis.tick_right(); ax.yaxis.set_label_position("right")
ax.spines["left"].set_visible(False); ax.spines["right"].set_visible(True)
for L, a_ in zip("abcdefg", axes):
    p_ = a_.get_position()
    fig.text(p_.x0 - (0.055 if L in "ad" else 0.035 if L != "g" else 0.03), p_.y1 + 0.012, L, fontsize=10, fontweight="bold", va="bottom")
hb = [Line2D([], [], color="black", marker="*", ms=8, lw=0, label="plain scVI")]
hb += [Line2D([], [], color=ARM_COLOR[a], marker="o", ms=3.8, lw=0, label=ARM_LABEL[a]) for a in ARMS]
hb += [Line2D([], [], **tool_style(mk, filled), label=lab) for _, _, mk, filled, lab in TOOLS]
fig.legend(handles=hb, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handletextpad=0.2, fontsize=7)
pts.to_csv(DATA / "fig4_points.csv", index=False)
check_and_save(fig, "fig4")
print(med.round(3).to_string())
