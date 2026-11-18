"""Main Figure 2 (methods figure): how the selection score (a, 0.4 batch + 0.6 biology), batch score (b) and biology score (c) change
with penalty strength on one task (ATAC small, conditioned decoder), all six penalties, seed means from figure_data/curves.csv
(strength 0 = conditioned scVI, left of the axis break). Each penalty's tuned strength (best selection score on this task,
transfer_strength.csv best_lam; the fits used in Figures 3 and 4) is marked on both axes and joined by a dotted line.
Writes figure_data/fig2_tuned_points.csv (drawn rows) and figure_data/table1_tuned.csv (the tuned readings)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.patches import ConnectionPatch
from matplotlib.lines import Line2D

TASK, COND = "atac_small", 1
SHOWN = ["discriminator", "reference", "pooled", "barycenter", "mmd", "sinkhorn"]
SHOWN_LABEL = {"discriminator": "JS discriminator", "reference": "reference critic", "pooled": "pooled critic",
               "barycenter": "barycenter critic", "mmd": "MMD", "sinkhorn": "Sinkhorn"}
ts = pd.read_csv(DATA / "transfer_strength.csv")
apply_style()
mpl.rcParams.update({"xtick.labelsize": 8, "ytick.labelsize": 8, "axes.labelsize": 9.5})
FS_L = 8.5
cv = pd.read_csv(DATA / "curves.csv")
d = cv[(cv.task == TASK) & (cv.cond == COND)]
assert d.arm.nunique() == 6 and d.n_fail.sum() == 0, "ATAC small, conditioned decoder: all six penalties and no failed fit are required"
assert d[["lam", "B", "C"]].notna().all().all(), "NaN in curves.csv for the drawn task"
assert ts[["best_lam", "best_B", "best_C", "best_S"]].notna().all().all(), "NaN in transfer_strength.csv"
curve = {}
for a in SHOWN:
    e = d[d.arm == a].sort_values("lam").reset_index(drop=True)
    assert e.lam.iloc[0] == 0
    curve[a] = e
b0, plain_bio = curve[SHOWN[0]].B.iloc[0], curve[SHOWN[0]].C.iloc[0]
assert all(abs(curve[a].B.iloc[0] - b0) < 1e-12 and abs(curve[a].C.iloc[0] - plain_bio) < 1e-12 for a in SHOWN)
tuned = {}
for a in SHOWN:
    r = ts[(ts.cond == COND) & (ts.task == TASK) & (ts.family == a)]; assert len(r) == 1; r = r.iloc[0]
    e = curve[a][curve[a].lam == r.best_lam]; assert len(e) == 1 and r.best_lam > 0
    assert abs(e.B.iloc[0] - r.best_B) < 1e-12 and abs(e.C.iloc[0] - r.best_C) < 1e-12   # same fits as the score figure
    tuned[a] = (r.best_lam, r.best_B, r.best_C, r.best_S)

# ---- selection score (0.4 batch + 0.6 biology), the score the tuned strength maximises ----
for a in SHOWN:
    curve[a]["S"] = 0.4 * curve[a].B + 0.6 * curve[a].C
    sw = curve[a][curve[a].lam > 0]
    assert abs(sw.S.max() - tuned[a][3]) < 1e-9 and sw.loc[sw.S.idxmax(), "lam"] == tuned[a][0], (a, "tuned strength is not the best selection score")
plain_S = 0.4 * b0 + 0.6 * plain_bio

# ---- layout: sizes in inches; (a) selection score on the left, (b) batch and (c) biology on the right ----
W, H = WIDTH_IN, 4.25
rect = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
AX, AW = 3.95, 2.80
fig = plt.figure(figsize=(W, H))
axs = fig.add_axes(rect(0.62, 0.95, 2.55, 3.02))
axb = fig.add_axes(rect(AX, 0.95, AW, 1.40), sharex=axs)
axt = fig.add_axes(rect(AX, 2.52, AW, 1.45), sharex=axs)

swept = np.concatenate([curve[a].lam.values[1:] for a in SHOWN])
lo, hi = int(np.floor(np.log10(swept.min()))), int(np.floor(np.log10(swept.max())))
X0 = 10.0 ** (lo - 1)                                      # conditioned scVI (strength 0) drawn one decade left of the first tick
xpos = lambda lam: np.where(np.asarray(lam) > 0, lam, X0)
axs.set_xscale("log")
axs.set_xlim(10 ** (lo - 1.35), 10 ** (hi + 0.6))
for ax in (axs, axb):
    ax.set_xticks([X0] + [10.0 ** k for k in range(lo, hi + 1)], [("0" if i == 0 else (f"{10.0 ** k:g}" if (k - lo) % 2 == 0 else ""))
                  for i, k in enumerate([lo - 1] + list(range(lo, hi + 1)))])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axt.tick_params(labelbottom=False)
def _lim(col):
    v = np.concatenate([curve[a][col].values for a in SHOWN]); r = v.max() - v.min()
    return (v.min() - 0.08 * r, v.max() + 0.08 * r)
for ax, col, y0 in ((axs, "S", plain_S), (axt, "B", b0), (axb, "C", plain_bio)):
    ax.axhline(y0, color=GREY, ls="-", lw=0.6, alpha=0.6, zorder=1)
    for a in SHOWN:
        e = curve[a]
        ax.plot(xpos(e.lam), e[col], "-o", color=ARM_COLOR[a], ms=2.4, lw=1.0, mew=0, zorder=2)
    ax.plot(X0, y0, "*", color="black", ms=9, mec="white", mew=0.4, zorder=6)
    ax.set_ylim(*_lim(col))
    xm = 10.0 ** (lo - 0.5)
    ax.plot([xm / 2, xm * 2], [0, 0], transform=ax.get_xaxis_transform(), color="white", lw=2, clip_on=False, zorder=3)
    for x in (xm / 1.5, xm * 1.5):
        ax.plot([x / 1.3, x * 1.3], [-0.04, 0.04], transform=ax.get_xaxis_transform(), color="black", lw=0.6, clip_on=False, zorder=4)
for a in SHOWN:
    s_, bt, ct, st = tuned[a]
    for ax, y in ((axs, st), (axt, bt), (axb, ct)):
        ax.plot(s_, y, "o", mfc="white", mec=ARM_COLOR[a], ms=5.0, mew=1.3, zorder=5)
    fig.add_artist(ConnectionPatch((s_, bt), (s_, ct), "data", "data", axesA=axt, axesB=axb, color=ARM_COLOR[a],
                                   ls=":", lw=0.9, shrinkA=3, shrinkB=3, zorder=3))
axs.set_ylabel("selection score"); axt.set_ylabel("batch score"); axb.set_ylabel("biology score")
axs.set_xlabel("penalty strength"); axb.set_xlabel("penalty strength")
for ax, L, dx in ((axs, "a", -0.2), (axt, "b", -0.2), (axb, "c", -0.2)):
    ax.text(dx, 1.0, L, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
h = [Line2D([], [], color=ARM_COLOR[a], marker="o", ms=3, lw=1.2, label=SHOWN_LABEL[a]) for a in SHOWN]
k = [Line2D([], [], color="black", marker="*", ms=8, lw=0, label="conditioned scVI"),
     Line2D([], [], color=GREY, marker="o", mfc="white", mec=GREY, ms=4.6, lw=0, label="tuned strength")]
leg = fig.legend(handles=h + k, loc="lower center", bbox_to_anchor=(0.5, 0.03 / H), ncol=4, handletextpad=0.3, columnspacing=1.0,
                 handlelength=1.3, labelspacing=0.3, fontsize=FS_L)
fig.canvas.draw(); bb = leg.get_window_extent()
assert bb.x0 >= fig.bbox.x0 and bb.x1 <= fig.bbox.x1, ("key wider than the figure", bb.x1 / fig.dpi, W)


pd.concat([curve[a][["arm", "lam", "B", "C", "S"]] for a in SHOWN]).rename(columns={"B": "batch", "C": "biology", "S": "selection"}).sort_values(
    ["arm", "lam"]).to_csv(DATA / "fig2_tuned_points.csv", index=False)
rows = [{"method": "conditioned scVI", "penalty strength": 0.0, "batch": b0, "biology": plain_bio, "selection score": 0.4 * b0 + 0.6 * plain_bio}]
rows += [{"method": SHOWN_LABEL[a], "penalty strength": tuned[a][0], "batch": tuned[a][1], "biology": tuned[a][2],
          "selection score": tuned[a][3]} for a in sorted(SHOWN, key=lambda a: -tuned[a][3])]
pd.DataFrame(rows).to_csv(DATA / "table1_tuned.csv", index=False)
bad = check_and_save(fig, "fig2_methods", exts=("png", "pdf"))
assert not bad, bad
