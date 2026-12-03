"""Figure 1: the model and the six alignment penalties (Pass 40 redesign, option B as approved by the first author, 2026-11-16).
Top row: scVI as a variational autoencoder, counts x -> encoder -> latent vector z (shown before correction) -> decoder -> output,
with the batch label s entering the decoder (dashed: the unconditioned decoder leaves it out). Middle row: the latent space before
training, the alignment penalty, and after training (batches as colours, cell types as marker shapes). Bottom row: one card per
penalty, grouped as network-based (JS discriminator; reference, pooled and barycenter Wasserstein critics) and explicit (MMD,
Sinkhorn). Drawn with matplotlib shapes in inch units on a canvas of the full text width (7.0 in) with no data read; the PNG is the
figure itself (no cropping). Point clouds are drawn from a fixed seed (RNG_SEED). SVG keeps the text as text (svg.fonttype none).
The helper functions were developed interactively and are kept as drawn; _sk_old, _sk_prev and _sk_prev2 are earlier sketch
versions that sketch2 still calls for some penalties."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figcommon import *
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon, FancyBboxPatch, Circle, Ellipse

apply_style()
mpl.rcParams["svg.hashsalt"] = "wcd-fig1"                  # fixed element ids: the SVG is byte-reproducible
mpl.rcParams["svg.fonttype"] = "none"                     # text stays editable text in the SVG
mpl.rcParams["savefig.bbox"] = "standard"                 # save the canvas as drawn: 7.0 in wide, no cropping

W = 7.0
FS = {'label': 8.5, 'block': 9.5, 'small': 7.6, 'cap': 7.0, 'head': 8.0, 'group': 9.0}
INK = '#2b2b2b'
MUTE = '#5a5a5a'
RNG_SEED = 20261116
MARK = ['o', '^']
BATCH_COL = ['#7b3294', '#a6611a', '#6b8e23']
ARMS6 = ['discriminator', 'reference', 'pooled', 'barycenter', 'mmd', 'sinkhorn']
HEAD = {'discriminator': 'JS\ndiscriminator', 'reference': 'reference\ncritic', 'pooled': 'pooled\ncritic', 'barycenter': 'barycenter\ncritic', 'mmd': 'MMD', 'sinkhorn': 'Sinkhorn'}
B_ = '#a6611a'
O_ = '#6b8e23'
TXT = {'fontsize': 7.5, 'ha': 'center', 'va': 'center', 'zorder': 8}
PURPLE = BATCH_COL[0]                                     # batch 1 colour (B_ and O_ are batches 2 and 3)


def canvas(W, H):
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return fig, ax

def tint(c, a):
    r, g, b = mpl.colors.to_rgb(c); return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))

def rbox(ax, x, y, w, h, fc, ec="none", lw=0.8, r=0.06, ls="-", z=1, alpha=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, alpha=alpha))

def arrow(ax, p, q, color=INK, lw=1.0, ms=7, ls="-", z=2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z))

def heat(ax, x, y, w, h, nr=7, nc=9, cmap="Blues", phase=0.0, z=3):
    i, j = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    v = 0.5 + 0.5 * np.sin(1.7 * i + 2.3 * j + phase) * np.cos(0.9 * i - 1.1 * j)
    cw, ch = w / nc, h / nr
    cm = plt.get_cmap(cmap)
    for a in range(nr):
        for b in range(nc):
            ax.add_patch(Rectangle((x + b * cw, y + h - (a + 1) * ch), cw * 0.92, ch * 0.88, fc=cm(0.15 + 0.75 * v[a, b]), ec="none", zorder=z))

def trapezoid_b(ax, x, y, w, hb_, hs, wide_left, label):
    pts = ([(x, y - hb_ / 2), (x + w, y - hs / 2), (x + w, y + hs / 2), (x, y + hb_ / 2)] if wide_left else
           [(x, y - hs / 2), (x + w, y - hb_ / 2), (x + w, y + hb_ / 2), (x, y + hs / 2)])
    ax.add_patch(Polygon(pts, closed=True, fc="#e8eef6", ec="#8aa3c2", lw=0.9, zorder=2))
    d = w * (hb_ + 2 * hs) / (3 * (hb_ + hs))          # centroid distance from the wide side
    cxt = x + d if wide_left else x + w - d
    ax.text(cxt, y, label, ha="center", va="center", fontsize=FS["block"], color=INK, zorder=3)

def latent_pts(ax, cx, cy, state, scale=1.0, n=6, ms=3.4):
    rng = np.random.default_rng(RNG_SEED)            # fixed seed: the drawing is reproducible
    for k in range(3):
        for c in range(2):
            if state == "before":    # batches apart; the two cell types apart within each batch
                centre = np.array([[-0.32, 0.12], [0.30, 0.14], [0.0, -0.18]])[k] + np.array([[-0.08, 0], [0.08, 0]])[c]; sd = 0.035
            else:                    # batches mixed; cell types still apart
                centre = np.array([[-0.24, 0.0], [0.24, 0.0]])[c]; sd = 0.075
            pts = centre + rng.normal(0, sd, size=(n, 2))
            ax.plot(cx + scale * pts[:, 0], cy + scale * pts[:, 1], MARK[c], ms=ms, color=BATCH_COL[k], mec="white", mew=0.4, ls="none", zorder=5)

def key_rows(ax, fig, cx, ky):
    """Each key row (label, gap, markers) centred on cx, using the measured label width."""
    rows = [("batch", [("o", BATCH_COL[k], "none", 4.6) for k in range(3)], 0.0),
            ("cell type", [(MARK[c], "white", INK, 4.8) for c in range(2)], -0.25)]
    r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
    for label, marks, dy in rows:
        t = ax.text(0, ky + dy, label, fontsize=9.5, ha="left", va="center", color=MUTE)
        bb = t.get_window_extent(r); tw = inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]
        step, gap = 0.17, 0.12
        total = tw + gap + step * (len(marks) - 1)
        x0 = cx - total / 2
        t.set_x(x0)
        for i, (m, fc, ec, ms) in enumerate(marks):
            ax.plot([x0 + tw + gap + step * i], [ky + dy], m, ms=ms, color=fc, mec=ec, mew=0.6 if ec != "none" else 0)

def pc(ax, cx, cy, col, n=7, sd=0.045, ms=3.6, seed=0, alpha=1.0, z=6):
    rng = np.random.default_rng(RNG_SEED + seed)
    pts = rng.normal(0, sd, size=(n, 2)) * np.array([1.2, 1.0])
    ax.plot(cx + pts[:, 0], cy + pts[:, 1], "o", ms=ms, color=col, mec="white", mew=0.4, ls="none", alpha=alpha, zorder=z)
    return pts

def ta(ax, p, q, color=INK, lw=0.8, ms=6):
    arrow(ax, p, q, color=color, lw=lw, ms=ms, z=7)

def _sk_old(ax, kind, cx, cy):
    col = ARM_COLOR[kind]
    if kind == "discriminator":                # c: classifier boundary with tinted sides; points pushed across
        hw, hh = 0.46, 0.30
        t = np.linspace(-hh, hh, 30); bx = cx + 0.05 * np.sin(np.pi * t / hh)      # gently curved boundary
        left = np.column_stack([np.r_[cx - hw, bx, cx - hw], np.r_[cy - hh, cy + t, cy + hh]])
        right = np.column_stack([np.r_[cx + hw, bx, cx + hw], np.r_[cy - hh, cy + t, cy + hh]])
        ax.add_patch(Polygon(left, closed=True, fc=tint(PURPLE, 0.14), ec="none", zorder=3))
        ax.add_patch(Polygon(right, closed=True, fc="#eeeeee", ec="none", zorder=3))
        ax.plot(bx, cy + t, color=col, lw=1.4, ls=(0, (3, 2)), zorder=5)
        pc(ax, cx - 0.27, cy, PURPLE, seed=1)
        pc(ax, cx + 0.27, cy + 0.12, B_, seed=2); pc(ax, cx + 0.27, cy - 0.12, O_, seed=3)
        ta(ax, (cx - 0.16, cy), (cx - 0.02, cy)); ta(ax, (cx + 0.15, cy + 0.08), (cx + 0.05, cy + 0.03))
        ax.text(cx, cy + hh + 0.07, "classifier", color=col, **TXT)
    elif kind == "reference":                  # d: target batch tagged "ref"
        pc(ax, cx - 0.28, cy + 0.14, PURPLE, seed=4); pc(ax, cx - 0.28, cy - 0.14, B_, seed=5)
        pc(ax, cx + 0.28, cy, O_, seed=6)
        ax.add_patch(Circle((cx + 0.28, cy), 0.13, fc="none", ec=col, lw=1.5, zorder=5))
        ax.text(cx + 0.28, cy + 0.22, "ref", color=col, fontweight="bold", **TXT)
        ta(ax, (cx - 0.17, cy + 0.11), (cx + 0.13, cy + 0.03)); ta(ax, (cx - 0.17, cy - 0.11), (cx + 0.13, cy - 0.03))
    elif kind == "pooled":                     # e: dashed outline labelled "rest"
        pc(ax, cx - 0.28, cy, PURPLE, seed=7)
        pc(ax, cx + 0.26, cy + 0.10, B_, seed=8); pc(ax, cx + 0.26, cy - 0.10, O_, seed=9)
        ax.add_patch(Ellipse((cx + 0.26, cy), 0.40, 0.46, fc="none", ec=col, lw=1.4, ls=(0, (2, 1.5)), zorder=5))
        ax.text(cx + 0.26, cy + 0.30, "rest", color=col, fontweight="bold", **TXT)
        ta(ax, (cx - 0.16, cy), (cx + 0.05, cy))
    elif kind == "barycenter":                 # f: the average as its own faint mixed cloud, diamond at its centre
        pc(ax, cx - 0.30, cy + 0.15, PURPLE, seed=10); pc(ax, cx - 0.30, cy - 0.15, B_, seed=11); pc(ax, cx + 0.32, cy + 0.06, O_, seed=12)
        for s_, c_ in ((13, PURPLE), (14, B_), (15, O_)):
            pc(ax, cx + 0.01, cy - 0.02, c_, n=4, sd=0.045, ms=3.0, seed=s_, alpha=0.40, z=4)
        ax.plot([cx + 0.01], [cy - 0.02], marker="D", ms=5, mfc="white", mec=col, mew=1.5, zorder=8)
        ax.text(cx + 0.01, cy - 0.22, "average", color=col, fontweight="bold", **TXT)
        for q in ((cx - 0.20, cy + 0.12), (cx - 0.20, cy - 0.12), (cx + 0.21, cy + 0.05)):
            ta(ax, q, (cx + 0.01 + (0.08 if q[0] > cx else -0.08), cy - 0.02 + (q[1] - cy) * 0.3))
    elif kind == "mmd":                        # g: kernel rings plus one kernel bump drawn as a bell curve
        dpts = [(-0.30, 0.02), (-0.20, -0.12), (-0.12, 0.08), (-0.26, 0.16)]
        rpts = [(0.08, -0.06), (0.16, 0.10), (0.26, -0.12), (0.32, 0.04)]
        for i_, (dx, dy) in enumerate(rpts):
            ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=(B_ if i_ % 2 else O_), mec="white", mew=0.4, zorder=6)
        for (dx, dy) in dpts:
            ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=PURPLE, mec="white", mew=0.4, zorder=6)
        for (dx, dy) in (dpts[2], rpts[0]):
            for r_ in (0.07, 0.13): ax.add_patch(Circle((cx + dx, cy + dy), r_, fc=col, ec="none", alpha=0.20, zorder=3))
        u = np.linspace(-0.16, 0.16, 50); bxc = cx + dpts[2][0]
        ax.plot(bxc + u, cy + 0.24 + 0.10 * np.exp(-0.5 * (u / 0.05) ** 2), color=col, lw=1.3, zorder=6)
        ax.text(bxc + 0.27, cy + 0.30, "kernel", color=col, **TXT)
    else:                                      # h: transport arrows from the purple points to the other batches
        dpts = [(-0.30, 0.14), (-0.26, -0.02), (-0.30, -0.16)]
        rpts = [(0.26, 0.16, B_), (0.30, 0.00, O_), (0.24, -0.15, B_)]
        for (dx, dy) in dpts: ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=PURPLE, mec="white", mew=0.4, zorder=6)
        for (dx, dy, c_) in rpts: ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=c_, mec="white", mew=0.4, zorder=6)
        for (a_, b_) in ((0, 0), (1, 1), (2, 2), (1, 0)):
            (x1, y1), (x2, y2, _) = dpts[a_], rpts[b_]
            ta(ax, (cx + x1 + 0.04, cy + y1), (cx + x2 - 0.04, cy + y2), color=col, lw=1.1, ms=6)

def _sk_prev(ax, kind, cx, cy):
    if kind != "sinkhorn":
        return _sk_old(ax, kind, cx, cy)
    col = ARM_COLOR[kind]
    dpts = [(-0.30, 0.14), (-0.26, -0.02), (-0.30, -0.16)]
    rpts = [(0.26, 0.16, B_), (0.30, 0.00, O_), (0.24, -0.15, B_)]
    for (dx, dy) in dpts: ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=PURPLE, mec="white", mew=0.4, zorder=6)
    for (dx, dy, c_) in rpts: ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=c_, mec="white", mew=0.4, zorder=6)
    for (a_, b_) in ((0, 0), (1, 1), (2, 2), (1, 2)):      # no crossings; one point splits its mass between two targets
        (x1, y1), (x2, y2, _) = dpts[a_], rpts[b_]
        ta(ax, (cx + x1 + 0.04, cy + y1), (cx + x2 - 0.04, cy + y2), color=col, lw=1.1, ms=6)

def _sk_prev2(ax, kind, cx, cy):
    col = ARM_COLOR[kind]
    if kind == "reference":                    # d, with every reference-batch point inside the ring
        pc(ax, cx - 0.28, cy + 0.14, PURPLE, seed=4); pc(ax, cx - 0.28, cy - 0.14, B_, seed=5)
        rx, R = cx + 0.28, 0.14
        rng = np.random.default_rng(RNG_SEED + 6)
        pts = rng.normal(0, 0.045, size=(7, 2))
        r = np.hypot(pts[:, 0], pts[:, 1]); lim = R - 0.045            # keep each dot (radius ~0.03 in) clear of the ring
        pts = pts * np.minimum(1, lim / np.maximum(r, 1e-9))[:, None]
        ax.plot(rx + pts[:, 0], cy + pts[:, 1], "o", ms=3.6, color=O_, mec="white", mew=0.4, ls="none", zorder=6)
        ax.add_patch(Circle((rx, cy), R, fc="none", ec=col, lw=1.5, zorder=5))
        ax.text(rx, cy + 0.23, "ref", color=col, fontweight="bold", **TXT)
        ta(ax, (cx - 0.17, cy + 0.11), (rx - R - 0.01, cy + 0.03)); ta(ax, (cx - 0.17, cy - 0.11), (rx - R - 0.01, cy - 0.03))
    elif kind == "mmd":                        # g removed: kernel rings only, no bell curve or label
        dpts = [(-0.30, 0.02), (-0.20, -0.12), (-0.12, 0.08), (-0.26, 0.16)]
        rpts = [(0.08, -0.06), (0.16, 0.10), (0.26, -0.12), (0.32, 0.04)]
        for i_, (dx, dy) in enumerate(rpts):
            ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=(B_ if i_ % 2 else O_), mec="white", mew=0.4, zorder=6)
        for (dx, dy) in dpts:
            ax.plot([cx + dx], [cy + dy], "o", ms=3.8, color=PURPLE, mec="white", mew=0.4, zorder=6)
        for (dx, dy) in (dpts[2], rpts[0]):
            for r_ in (0.07, 0.13): ax.add_patch(Circle((cx + dx, cy + dy), r_, fc=col, ec="none", alpha=0.20, zorder=3))
    else:
        _sk_prev(ax, kind, cx, cy)

def sketch2(ax, kind, cx, cy):
    if kind != "discriminator":
        return _sk_prev2(ax, kind, cx, cy)
    col = ARM_COLOR[kind]; hw, hh = 0.46, 0.28          # two batches, one boundary; arrows start clear of the dots
    t = np.linspace(-hh, hh, 30); bx = cx + 0.05 * np.sin(np.pi * t / hh)
    left = np.column_stack([np.r_[cx - hw, bx, cx - hw], np.r_[cy - hh, cy + t, cy + hh]])
    right = np.column_stack([np.r_[cx + hw, bx, cx + hw], np.r_[cy - hh, cy + t, cy + hh]])
    ax.add_patch(Polygon(left, closed=True, fc=tint(PURPLE, 0.14), ec="none", zorder=3))
    ax.add_patch(Polygon(right, closed=True, fc=tint(B_, 0.14), ec="none", zorder=3))
    ax.plot(bx, cy + t, color=col, lw=1.4, ls=(0, (3, 2)), zorder=5)
    lp = pc(ax, cx - 0.31, cy, PURPLE, seed=1, sd=0.04); rp = pc(ax, cx + 0.31, cy, B_, seed=2, sd=0.04)
    gap = 0.035                                          # marker radius (~0.025 in) plus a margin
    ta(ax, (cx - 0.31 + lp[:, 0].max() + gap, cy), (cx - 0.06, cy))
    ta(ax, (cx + 0.31 + rp[:, 0].min() - gap, cy), (cx + 0.06, cy))
    ax.text(cx, cy + hh + 0.07, "classifier", color=col, **TXT)


SX, SY = 1.05, 1.65             # draft: spread each sketch to fill the 1.15 in card body (was about 0.6 in tall)
MS, MS1, SD = 4.6, 4.8, 0.055   # larger dots and clouds (were 3.6 / 3.8 / 0.045)

def sketch3(ax, kind, cx, cy):
    col = ARM_COLOR[kind]
    P = lambda dx, dy: (cx + SX * dx, cy + SY * dy)
    cloud = lambda dx, dy, c_, seed, **k: pc(ax, *P(dx, dy), c_, seed=seed, ms=k.pop("ms", MS), sd=k.pop("sd", SD), **k)
    dot = lambda dx, dy, c_: ax.plot(*[[v] for v in P(dx, dy)], "o", ms=MS1, color=c_, mec="white", mew=0.4, zorder=6)
    if kind == "discriminator":
        hw, hh = 0.46, 0.40
        t = np.linspace(-hh, hh, 30); bx = cx + 0.05 * np.sin(np.pi * t / hh)
        left = np.column_stack([np.r_[cx - hw, bx, cx - hw], np.r_[cy - hh, cy + t, cy + hh]])
        right = np.column_stack([np.r_[cx + hw, bx, cx + hw], np.r_[cy - hh, cy + t, cy + hh]])
        ax.add_patch(Polygon(left, closed=True, fc=tint(PURPLE, 0.14), ec="none", zorder=3))
        ax.add_patch(Polygon(right, closed=True, fc=tint(B_, 0.14), ec="none", zorder=3))
        ax.plot(bx, cy + t, color=col, lw=1.4, ls=(0, (3, 2)), zorder=5)
        L, gap, tip = 0.085, 0.045, 0.06                  # arrow length, clearance from the cloud, distance of the tip from the boundary
        r1 = np.random.default_rng(RNG_SEED + 1).normal(0, 0.05, size=(7, 2)) * np.array([1.2, 1.0])
        r2 = np.random.default_rng(RNG_SEED + 4).normal(0, 0.05, size=(7, 2)) * np.array([1.2, 1.0])
        x1 = cx - tip - L - gap - r1[:, 0].max(); x2 = cx + tip + L + gap - r2[:, 0].min()
        pc(ax, x1, cy, PURPLE, seed=1, sd=0.05, ms=MS); pc(ax, x2, cy, B_, seed=4, sd=0.05, ms=MS)
        ta(ax, (cx - tip - L, cy), (cx - tip, cy))
        ta(ax, (cx + tip + L, cy), (cx + tip, cy))
        ax.text(cx, cy + hh + 0.08, "classifier", color=col, **TXT)
    elif kind == "reference":
        cloud(-0.28, 0.15, PURPLE, 4); cloud(-0.28, -0.15, B_, 5)
        rx, ry = P(0.27, 0)[0], cy; R = 0.19
        rng = np.random.default_rng(RNG_SEED + 6)
        pts = rng.normal(0, SD, size=(7, 2))
        r = np.hypot(pts[:, 0], pts[:, 1]); lim = R - 0.055
        pts = pts * np.minimum(1, lim / np.maximum(r, 1e-9))[:, None]
        ax.plot(rx + pts[:, 0], ry + pts[:, 1], "o", ms=MS, color=O_, mec="white", mew=0.4, ls="none", zorder=6)
        ax.add_patch(Circle((rx, ry), R, fc="none", ec=col, lw=1.6, zorder=5))
        ax.text(rx, ry + R + 0.09, "ref", color=col, fontweight="bold", **TXT)
        ta(ax, P(-0.15, 0.13), (rx - R - 0.02, ry + 0.05)); ta(ax, P(-0.15, -0.13), (rx - R - 0.02, ry - 0.05))
    elif kind == "pooled":
        cloud(-0.28, 0, PURPLE, 7)
        cloud(0.25, 0.11, B_, 8); cloud(0.25, -0.11, O_, 9)
        ex = P(0.25, 0)[0]
        ax.add_patch(Ellipse((ex, cy), 0.44, 0.66, fc="none", ec=col, lw=1.5, ls=(0, (2, 1.5)), zorder=5))
        ax.text(ex, cy + 0.33 + 0.09, "rest", color=col, fontweight="bold", **TXT)
        ta(ax, P(-0.15, 0), (ex - 0.24, cy))
    elif kind == "barycenter":
        cloud(-0.30, 0.15, PURPLE, 10); cloud(-0.30, -0.15, B_, 11); cloud(0.31, 0.06, O_, 12)
        mx, my = P(0.01, -0.02)
        for s_, c_ in ((13, PURPLE), (14, B_), (15, O_)):
            pc(ax, mx, my, c_, n=4, sd=SD, ms=3.6, seed=s_, alpha=0.40, z=4)
        ax.plot([mx], [my], marker="D", ms=6.5, mfc="white", mec=col, mew=1.7, zorder=8)
        ax.text(mx, my - 0.26, "average", color=col, fontweight="bold", **TXT)
        for (dx, dy) in ((-0.19, 0.12), (-0.19, -0.12), (0.20, 0.05)):
            q = P(dx, dy)
            ta(ax, q, (mx + (0.09 if dx > 0 else -0.09), my + (q[1] - my) * 0.3))
    elif kind == "mmd":
        dpts = [(-0.30, 0.02), (-0.20, -0.12), (-0.12, 0.08), (-0.26, 0.16)]
        rpts = [(0.08, -0.06), (0.16, 0.10), (0.26, -0.12), (0.32, 0.04)]
        for i_, (dx, dy) in enumerate(rpts): dot(dx, dy, B_ if i_ % 2 else O_)
        for (dx, dy) in dpts: dot(dx, dy, PURPLE)
        for (dx, dy) in (dpts[2], rpts[0]):
            for r_ in (0.085, 0.16): ax.add_patch(Circle(P(dx, dy), r_, fc=col, ec="none", alpha=0.20, zorder=3))
    else:
        dpts = [(-0.30, 0.14), (-0.26, -0.02), (-0.30, -0.16)]
        rpts = [(0.26, 0.16, B_), (0.30, 0.00, O_), (0.24, -0.15, B_)]
        for (dx, dy) in dpts: dot(dx, dy, PURPLE)
        for (dx, dy, c_) in rpts: dot(dx, dy, c_)
        for (a_, b_) in ((0, 0), (1, 1), (2, 2), (1, 2)):
            (x1, y1), (x2, y2, _) = dpts[a_], rpts[b_]
            ta(ax, P(x1 + 0.045, y1), P(x2 - 0.045, y2), color=col, lw=1.2, ms=6.5)

def card_new(ax, kind, x, y, w, h):                     # captions removed (⑧)
    col = ARM_COLOR[kind]; hb = 0.40
    ax.add_patch(FancyBboxPatch((x + 0.02, y - 0.025), w, h, boxstyle="round,pad=0,rounding_size=0.07", fc="black", ec="none", alpha=0.07, zorder=1))
    rbox(ax, x, y, w, h, fc="white", ec="#d9d9d9", lw=0.6, r=0.07, z=2)
    ax.add_patch(FancyBboxPatch((x, y + h - hb), w, hb, boxstyle="round,pad=0,rounding_size=0.07", fc=tint(col, 0.35), ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y + h - hb), w, hb / 2, fc=tint(col, 0.35), ec="none", zorder=3))
    ax.text(x + w / 2, y + h - hb / 2, HEAD[kind], ha="center", va="center", fontsize=FS["head"], fontweight="bold", color=INK, linespacing=1.0, zorder=4)
    sketch3(ax, kind, x + w / 2, y + (h - hb) / 2)

def row_cards(ax, y, h, fn, x0=0.05, gap=0.08, gsep=0.22, brackets=True):
    w = (W - 2 * x0 - 5 * gap - gsep) / 6
    xs = [x0 + i * (w + gap) + (gsep if i >= 4 else 0) for i in range(6)]
    for k, x in zip(ARMS6, xs): fn(ax, k, x, y, w, h)
    if brackets:
        yb = y + h + 0.12
        for xa, xb, t in ((xs[0], xs[3] + w, "network-based"), (xs[4], xs[5] + w, "explicit")):
            ax.plot([xa, xa, xb, xb], [yb - 0.05, yb, yb, yb - 0.05], color=MUTE, lw=0.7)
            ax.text((xa + xb) / 2, yb + 0.04, t, ha="center", va="bottom", fontsize=FS["group"], color=INK, fontweight="bold")
    return xs, w


def draw():
    fig, ax = canvas(W, 4.89)
    yc = 3.96; x0 = (W - 6.64) / 2; X = lambda v: x0 + v
    heat(ax, X(0.0), yc - 0.33, 0.75, 0.66, phase=0.0)
    ax.text(X(0.375), yc - 0.45, "counts $x$", ha="center", va="top", fontsize=FS["label"], color=INK)
    arrow(ax, (X(0.80), yc), (X(1.03), yc))
    trapezoid_b(ax, X(1.07), yc, 1.05, 0.86, 0.42, True, "encoder")
    arrow(ax, (X(2.15), yc), (X(2.63), yc))
    rbox(ax, X(2.67), yc - 0.42, 1.30, 0.84, fc="#e3edf8", ec="#0072B2", lw=1.1, r=0.10, z=2)
    latent_pts(ax, X(3.32), yc, "before", scale=1.05, n=5, ms=4.8)
    ax.text(X(3.32), yc - 0.50, "latent vector $z$", ha="center", va="top", fontsize=FS["label"], color=INK)
    arrow(ax, (X(4.00), yc), (X(4.48), yc))
    trapezoid_b(ax, X(4.52), yc, 1.05, 0.86, 0.42, False, "decoder")
    arrow(ax, (X(5.60), yc), (X(5.85), yc))
    heat(ax, X(5.89), yc - 0.33, 0.75, 0.66, phase=0.35)
    ax.text(X(6.265), yc - 0.45, "reconstructed\ncounts $\\hat{x}$", ha="center", va="top", fontsize=FS["label"], color=INK, linespacing=1.1)
    gx, ty = X(4.24), yc + 0.68
    rbox(ax, gx - 0.55, ty - 0.15, 1.10, 0.30, fc="white", ec=INK, lw=0.8, r=0.15, ls=(0, (3, 2)), z=2)
    ax.text(gx, ty, "batch label $s$", ha="center", va="center", fontsize=FS["label"], color=INK)
    ax.plot([gx, gx], [ty - 0.15, yc + 0.13], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    arrow(ax, (gx, yc + 0.13), (X(4.50), yc + 0.13), ls=(0, (3, 2)), lw=0.8, ms=6)
    lx = W / 2; yb = 2.52
    ax.plot([lx, lx], [yc - 0.68, yb + 0.40], color="#b5651d", lw=0.8, ls=(0, (2, 2)))
    for px, st, ttl in ((lx - 2.10, "before", "before training"), (lx + 2.10, "after", "after training")):
        rbox(ax, px - 0.95, yb - 0.42, 1.90, 0.84, fc="#f6f8fb", ec="#c9d6e6", lw=0.8, r=0.10, z=1)
        latent_pts(ax, px, yb, st, scale=1.45, ms=5.4)
        ax.text(px, yb + 0.48, ttl, ha="center", va="bottom", fontsize=10.5, color=INK)
    arrow(ax, (lx - 1.05, yb + 0.08), (lx + 1.05, yb + 0.08), color="#b5651d", lw=1.4, ms=9)
    ax.text(lx, yb + 0.16, "alignment penalty", ha="center", va="bottom", fontsize=9.5, color="#8a4a12", linespacing=1.05)
    ky = yb - 0.15
    key_rows(ax, fig, lx, ky)
    row_cards(ax, 0.08, 1.55, card_new)
    return fig

fig = draw()
bad = check_and_save(fig, "fig1", exts=("png", "pdf", "svg"))
assert not bad, bad
