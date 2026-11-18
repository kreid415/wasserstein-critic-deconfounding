"""Main Figure 4, batch score against biology score (file fig4.py / fig4.png), batch-conditioned decoder. a: change from conditioned scVI,
median over the six real tasks (large markers, black edge); b-g: each task (order of Figure 3; markers smaller).
Penalties at the strength with the highest selection score on that task (figure_data/transfer_strength.csv best_B, best_C); sysVI at
10 dimensions at its best setting on that task (same file); fixed settings from figure_data/single_methods.csv (conditioned scVI none|0|10,
scvi-tools adversary scvi_adv|0|10, Harmony at its default 50 PCs harmony|2|50, Scanorama at its default 100 dimensions scanorama|20|100,
PCA pca|0|50). The points file also holds the tools not drawn (Harmony and Scanorama at 10 dimensions, PCA at 10 dimensions).
Reads figure_data/transfer_strength.csv and single_methods.csv; writes figure_data/fig4_points.csv with every value computed.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.lines import Line2D

apply_style()
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9})
COND = 1
ts = pd.read_csv(DATA / "transfer_strength.csv"); ts = ts[(ts.cond == COND) & ts.task.isin(REAL_TASKS)]
sm = pd.read_csv(DATA / "single_methods.csv"); sm = sm[(sm.cond == COND) & sm.task.isin(REAL_TASKS)]
assert ts[["best_B", "best_C"]].notna().all().all() and sm[["B", "C"]].notna().all().all(), "NaN in transfer_strength.csv or single_methods.csv"
# (key, source, marker, filled, label)
ALL_TOOLS = [("scvi_adv|0|10", "fixed", "o", False, "scvi-tools adversary"),
         ("harmony", "tuned", "s", False, "Harmony, 10 dims (tuned)"), ("harmony|2|50", "fixed", "s", True, "Harmony, 50 PCs (default)"),
         ("scanorama", "tuned", "D", False, "Scanorama, 10 dims (tuned)"), ("scanorama|20|100", "fixed", "D", True, "Scanorama, 100 dims (default)"),
         ("sysvi", "tuned", "^", False, "sysVI, 10 dims (tuned)"),
         ("pca|0|10", "fixed", "X", False, "PCA, 10 dims"), ("pca|0|50", "fixed", "X", True, "PCA, 50 dims")]


def point(key, source, t):
    if source == "fixed":
        r = sm[(sm.name == key) & (sm.task == t)]; assert len(r) == 1, (key, t); return float(r.B.iloc[0]), float(r.C.iloc[0])
    r = ts[(ts.family == key) & (ts.task == t)]; assert len(r) == 1, (key, t); return float(r.best_B.iloc[0]), float(r.best_C.iloc[0])


rows = []
for t in REAL_TASKS:
    b0, c0 = point("none|0|10", "fixed", t)
    rows.append(dict(task=t, method="conditioned scVI", setting="fixed", B=b0, C=c0, dB=0.0, dC=0.0))
    for a in ARMS:
        b, c = point(a, "tuned", t); rows.append(dict(task=t, method=ARM_LABEL[a], setting="tuned", B=b, C=c, dB=b - b0, dC=c - c0))
    for key, src, _, _, lab in ALL_TOOLS:
        b, c = point(key, src, t); rows.append(dict(task=t, method=lab, setting=src, B=b, C=c, dB=b - b0, dC=c - c0))
pts = pd.DataFrame(rows)
assert pts[["B", "C", "dB", "dC"]].notna().all().all(), "NaN in the placement table"
pts.to_csv(DATA / "fig4_points.csv", index=False)
f = pts

PEN = {ARM_LABEL[a]: a for a in ARMS}
TOOLS = {"scvi-tools adversary": "P", "Harmony, 50 PCs (default)": "s", "Scanorama, 100 dims (default)": "^",
         "sysVI, 10 dims (tuned)": "D", "PCA, 50 dims": "v"}
TNAME = {"Harmony, 50 PCs (default)": "Harmony, 50 PCs", "Scanorama, 100 dims (default)": "Scanorama, 100 dims", "sysVI, 10 dims (tuned)": "sysVI"}
ORDER = ["atac_large", "immune", "pancreas", "lung", "atac_small", "immune_hum_mou"]      # Figure 3's order
assert set(PEN) | set(TOOLS) | {"conditioned scVI"} <= set(f.method)
assert (f.groupby("method").task.nunique() == 6).all()
med = f.groupby("method")[["dB", "dC"]].median()

def style(m):
    if m == "conditioned scVI": return dict(marker="*", color="black", ms=11, mec="white", mew=0.4)
    if m in PEN: return dict(marker="o", color=ARM_COLOR[PEN[m]], ms=6, mec="white", mew=0.4)
    return dict(marker=TOOLS[m], color="#8a8a8a", ms=6, mec="#3a3a3a", mew=0.6)
SHOW = ["conditioned scVI"] + list(PEN) + list(TOOLS)
handles = [Line2D([], [], ls="none", label=TNAME.get(m, m), **style(m)) for m in SHOW]

def median_panel(ax):
    ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0); ax.axvline(0, color="#bbbbbb", lw=0.7, zorder=0)
    for m in SHOW:
        ax.plot(med.loc[m, "dB"], med.loc[m, "dC"], ls="none", zorder=5 if m == "conditioned scVI" else 4, **style(m))
    ax.set_xlabel("batch score minus conditioned scVI's"); ax.set_ylabel("biology score minus conditioned scVI's")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# ---- B2: median panel large (left), six task panels small (right, 2 x 3) ----
fig = plt.figure(figsize=(7.0, 5.0))
axg = fig.add_axes([0.10, 0.30, 0.40, 0.63])
median_panel(axg)
for m in SHOW:                                                         # medians drawn larger, as in option C
    s_ = style(m); s_["ms"] *= 1.5; s_["mec"] = "black"; s_["mew"] = 0.9
    axg.plot(med.loc[m, "dB"], med.loc[m, "dC"], ls="none", zorder=5 if m == "conditioned scVI" else 4, **s_)
axg.set_title("median over the six tasks", fontsize=10, loc="left")
axg.text(-0.16, 1.03, "a", transform=axg.transAxes, fontsize=12, fontweight="bold")
gs = fig.add_gridspec(3, 2, left=0.62, right=0.99, top=0.93, bottom=0.30, wspace=0.42, hspace=0.75)
for k, t in enumerate(ORDER):
    ax = fig.add_subplot(gs[k // 2, k % 2]); e = f[f.task == t]
    for m in SHOW:
        r = e[e.method == m].iloc[0]
        ax.plot(r.B, r.C, ls="none", zorder=4 if m == "conditioned scVI" else 3, **{**style(m), "ms": style(m)["ms"] * 0.6})
    ax.set_title("human–mouse" if t == "immune_hum_mou" else TASK_LABEL[t], fontsize=8, loc="left", pad=2)
    ax.tick_params(labelsize=6.5, length=2)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3)); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if k % 2 == 0: ax.set_ylabel("biology", fontsize=7.5)
    if k // 2 == 2: ax.set_xlabel("batch score", fontsize=7.5)
    ax.text(-0.42, 1.12, "bcdefg"[k], transform=ax.transAxes, fontsize=10, fontweight="bold")
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False, handletextpad=0.3, columnspacing=1.0)
bad = check_and_save(fig, "fig4", exts=("png", "pdf")); assert not bad, bad
print(med.loc[SHOW].round(3).to_string())
