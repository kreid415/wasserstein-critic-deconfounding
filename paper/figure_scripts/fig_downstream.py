"""Downstream figure (Pass 37; tools tuned, Pass 40): downstream biology near matched batch removal, as differences from plain scVI, one panel per measure.
(a) Label-transfer macro F1 minus plain scVI's with the same decoder (figure_data/label_transfer.csv, first-crossing fits), with the
rule of figS3.py: one dot per real task, black tick = median over the tasks compared at b* (the low-signal immune pair with the
batch-conditioned decoder is drawn but not in the median). (b-d) Neighbourhood purity, rare-cell-type purity and marker-gene
Jaccard minus plain scVI's (direct biology check, rows of paper/tools/biology_check_table.task_rows): penalties at their
first-crossing fits against plain scVI with the same decoder; in grey on the right, against batch-conditioned plain scVI, the
scvi-tools adversary, Harmony, Scanorama and sysVI at their best 10-dimension setting on each task, Harmony at 50 PCs and
Scanorama at 100 dimensions (their defaults) and PCA with 10 and 50 dimensions (Pass 40; scANVI not shown); black tick = mean over
the real tasks with a value (figure_data/res5_biology_tuned.json, biology_check_table.tuned_means). Writes every plotted value to figure_data/fig_downstream_points.csv and
stops if a mean differs from res5_biology_tuned.json or a median from the macro-F1 rows of figS3_values.csv (written by figS3.py)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from figcommon import *
import biology_check_table as bio
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

apply_style()
DEC = {1: "conditioned", 0: "unconditioned"}
TOOLS = ["scvi_adv", "harmony", "harmony_default", "scanorama", "scanorama_default", "sysvi", "pca", "pca50"]
TOOL_LABEL = {"scvi_adv": "scvi-tools adversary", "harmony": "Harmony, 10, tuned", "harmony_default": "Harmony, 50 PCs",
              "scanorama": "Scanorama, 10, tuned", "scanorama_default": "Scanorama, 100 dims", "sysvi": "sysVI, tuned",
              "pca": "PCA, 10 dims", "pca50": "PCA, 50 dims"}
PANELS = [("a", "label-transfer macro F1", "Label transfer: macro F1 over cell types"),
          ("b", "purity_diff", "Neighbourhood purity"),
          ("c", "rare_purity_diff", "Rare-cell-type purity"),
          ("d", "marker_jaccard_diff", "Marker-gene overlap (Jaccard)")]

# ---- panel a: macro F1 minus plain scVI's, median over the tasks compared at b* (the rule of figS3.py)
low = pd.read_csv(DATA / "low_signal_pairs.csv")
LOWSET = {(r.task, int(r.cond)) for r in low[low.low_signal].itertuples() if r.task in REAL_TASKS}
assert LOWSET == {("immune", 1)}, LOWSET
mac = pd.read_csv(DATA / "label_transfer.csv")
mac = mac[mac.task.isin(REAL_TASKS)].set_index(["cond", "task", "arm"]).f1_mean
rows = []
for c in COND_ORDER:
    for a in ARMS:
        d = {t: mac[(c, t, a)] - mac[(c, t, "none")] for t in REAL_TASKS}
        rows += [dict(panel="a", measure=PANELS[0][1], method=a, decoder=DEC[c], task=t, value=v, kind="point") for t, v in d.items()]
        rows.append(dict(panel="a", measure=PANELS[0][1], method=a, decoder=DEC[c], task="median", kind="summary",
                         value=float(np.median([d[t] for t in REAL_TASKS if (t, c) not in LOWSET]))))
s3 = pd.read_csv(DATA / "figS3_values.csv", float_precision="round_trip")
s3 = s3[(s3.celltype == "macro F1") & s3.arm.isin(ARMS)].assign(decoder=lambda x: x.cond.map(DEC))
s3_med = s3[[(t, c) not in LOWSET for t, c in zip(s3.task, s3.cond)]].groupby(["arm", "decoder"])["diff"].median()
for r in rows:
    if r["kind"] == "summary":
        assert r["value"] == s3_med[(r["method"], r["decoder"])], r                # the same median as figS3.py's rule
    else:
        assert r["value"] == s3.set_index(["arm", "decoder", "task"])["diff"][(r["method"], r["decoder"], r["task"])], r

# ---- panels b-d: per-task values of the direct biology check; means over tasks must be those of Table S10
bt = bio.task_rows(DATA, tool_settings="tuned")
res5 = {(r["method"], r["decoder"]): r for r in json.loads((DATA / "res5_biology_tuned.json").read_text())["rows"]}
groups = [(a, DEC[c]) for a in ARMS for c in COND_ORDER] + [(m, bt[bt.method == m].decoder.iloc[0]) for m in TOOLS]
for L, col, _ in PANELS[1:]:
    for m, dec in groups:
        v = bt[(bt.method == m) & (bt.decoder == dec)].set_index("task")[col + "_mean"].dropna()
        assert abs(v.mean() - res5[(m, dec)][col]) <= 1e-12, (col, m, dec, v.mean(), res5[(m, dec)][col])
        rows += [dict(panel=L, measure=col, method=m, decoder=dec, task=t, value=float(v[t]), kind="point") for t in REAL_TASKS if t in v]
        rows.append(dict(panel=L, measure=col, method=m, decoder=dec, task="mean", value=float(v.mean()), kind="summary"))
pts = pd.DataFrame(rows)[["panel", "measure", "method", "decoder", "task", "value", "kind"]]
pts.to_csv(DATA / "fig_downstream_points.csv", index=False)

# ---- drawing: x = penalty (batch-conditioned filled, unconditioned open) then, after a gap, the tools in grey
XP = {(a, dec): i + (-0.19 if dec == "conditioned" else 0.19) for i, a in enumerate(ARMS) for dec in DEC.values()}
XT = {m: 6.6 + 0.8 * k for k, m in enumerate(TOOLS)}
OFF = dict(zip(REAL_TASKS, np.linspace(-0.11, 0.11, len(REAL_TASKS))))
fig, axes = plt.subplots(4, 1, figsize=(WIDTH_IN, 7.0), sharex=True,
                         gridspec_kw=dict(hspace=0.45, left=0.1, right=0.99, top=0.965, bottom=0.13))
for ax, (L, col, title) in zip(axes, PANELS):
    ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=1)
    p = pts[pts.panel == L]
    for (m, dec), g in p.groupby(["method", "decoder"], sort=False):
        tool = m in TOOLS
        x0, color = (XT[m], GREY) if tool else (XP[(m, dec)], ARM_COLOR[m])
        for r in g[g.kind == "point"].itertuples():
            low_pair = L == "a" and (r.task, 1 if dec == "conditioned" else 0) in LOWSET
            face = "white" if dec == "unconditioned" else color
            ax.plot(x0 + OFF[r.task], r.value, "o", ms=3.0, mfc=face, mec="black" if low_pair else (color if face == "white" else "white"),
                    mew=0.9 if low_pair or face == "white" else 0.3, zorder=3)
        summ = g[g.kind == "summary"].value.iloc[0]
        ax.plot([x0 - 0.16, x0 + 0.16], [summ] * 2, color="black", lw=1.6, zorder=4, solid_capstyle="butt")
    if L != "a":
        ax.axvline(6.0, color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_title(title, pad=3)
    ax.set_ylabel("difference from\nplain scVI")
    ax.text(-0.075, 1.04, L, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
    ax.margins(y=0.08)
axes[-1].set_xticks(list(range(6)) + list(XT.values()))
axes[-1].set_xticklabels([ARM_LABEL[a] for a in ARMS] + [TOOL_LABEL[m] for m in TOOLS], fontsize=7, rotation=30, ha="right",
                         rotation_mode="anchor")
axes[-1].set_xlim(-0.5, XT[TOOLS[-1]] + 0.45)
for ax in axes:
    ax.tick_params(axis="x", length=0)
h = [Line2D([], [], marker="o", color=GREY, mec="white", mew=0.3, lw=0, ms=3.6, label="batch-conditioned decoder"),
     Line2D([], [], marker="o", mfc="white", mec=GREY, mew=0.9, lw=0, ms=3.6, label="unconditioned decoder"),
     Line2D([], [], marker="o", color=GREY, mec="black", mew=0.9, lw=0, ms=3.6, label="low-signal pair, not in the median"),
     Line2D([], [], color="black", lw=1.6, label="median (a) or mean (b-d) over tasks")]
axes[0].legend(handles=h, loc="center left", bbox_to_anchor=(6.3, 0.5), bbox_transform=blended_transform_factory(axes[0].transData, axes[0].transAxes),
               ncol=1, fontsize=6.5,
               handlelength=1.2, handletextpad=0.5, labelspacing=0.35, borderpad=0.0)
check_and_save(fig, "fig_downstream")
print(pts[pts.kind == "summary"].groupby(["panel", "decoder"]).value.agg(["min", "max"]).round(4).to_string())
