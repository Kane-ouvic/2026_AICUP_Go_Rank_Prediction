#!/usr/bin/env python3
"""Figures of the report and of the repository README (static PNG, white surface, English labels).
All numbers are aggregates recorded during the competition or by docs/VERIFICATION.md's run of make_submission.py
(out-of-fold scores on the 4,567 fit questions, leaderboard scores).

  make_figures.py <output dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
PUBLIC, PRIVATE = 0.7685244, 0.7373199      # the counted file on the Public board (400 questions) and on the Private board (the other 400)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
T_BLUE, T_ORANGE, T_AQUA, T_VIOLET, T_YELLOW, T_GRAY = "#dcebfd", "#fde4d5", "#d3f3ec", "#e6e0fa", "#fdf0cf", "#f1f1f1"
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 220, "savefig.dpi": 220, "savefig.facecolor": "white"})
plt.rcParams["hatch.linewidth"] = 0.6


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", name)


# ============================================================================================ diagram kit
# Pictograms for the two diagrams: Go boards, networks as stacks of slabs, vectors, bar glyphs, score matrices, connectors.
# Coordinates are in units of 0.1 inch.
WOOD, WOOD_LINE = "#f3e4c0", "#b89b62"
STONES = [(1, 3, "b"), (3, 3, "w"), (3, 1, "b"), (1, 1, "w"), (2, 2, "b"), (3, 2, "w"), (1, 2, "w")]
DASH = (0, (2.4, 1.7))


def hexmix(c0, c1, t):
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def canvas(w, h):
    """Axes in units of 0.1 inch, equal aspect, no frame."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w * 10); ax.set_ylim(0, h * 10); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def txt(ax, x, y, s, size=8.6, color=INK, weight="normal", ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=8, linespacing=1.22, **kw)


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.8, z=2.0, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls)
    ax.add_patch(p)
    return p


def module(ax, x, y, w, h, n, fc, ec, frozen=False, z=2.0, gap=0.55):
    """A network drawn as n upright slabs (blocks of layers); hatched when its weights are frozen."""
    sw = (w - gap * (n - 1)) / n
    for i in range(n):
        xi = x + i * (sw + gap)
        r = min(0.45, sw / 3)
        if frozen:
            ax.add_patch(FancyBboxPatch((xi, y), sw, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="#ffffff", ec=hexmix(ec, "#ffffff", 0.35),
                                        lw=0, hatch="//////", zorder=z))
            rbox(ax, xi, y, sw, h, "none", ec, lw=1.1, r=r, z=z + 0.01)
        else:
            rbox(ax, xi, y, sw, h, fc, ec, lw=1.1, r=r, z=z)


def board(ax, x, y, s, n=5, stones=(), mark=None, z=3.0):
    """Go board glyph: stones = (column, row, 'b' | 'w'); mark = (column, row, colour) rings the move that was played."""
    ax.add_patch(Rectangle((x, y), s, s, fc=WOOD, ec=WOOD_LINE, lw=0.9, zorder=z))
    m = s * 0.15
    st = (s - 2 * m) / (n - 1)
    for i in range(n):
        ax.plot([x + m, x + s - m], [y + m + i * st] * 2, color=WOOD_LINE, lw=0.5, zorder=z + 0.01, solid_capstyle="butt")
        ax.plot([x + m + i * st] * 2, [y + m, y + s - m], color=WOOD_LINE, lw=0.5, zorder=z + 0.01, solid_capstyle="butt")
    for i, j, c in stones:
        ax.add_patch(Circle((x + m + i * st, y + m + j * st), st * 0.43, fc="#222222" if c == "b" else "#ffffff", ec="#222222", lw=0.6, zorder=z + 0.02))
    if mark is not None:
        i, j, col = mark
        ax.add_patch(Circle((x + m + i * st, y + m + j * st), st * 0.66, fc="none", ec=col, lw=1.6, zorder=z + 0.03))


def boards(ax, x, y, s, k=3, d=0.8, stones=STONES, mark=None, z=3.0):
    """k boards stacked towards the upper right (a set of games); the front board shows a position."""
    for i in range(k - 1, 0, -1):
        board(ax, x + i * d, y + i * d, s, z=z - 0.2 * i)
    board(ax, x, y, s, stones=stones, mark=mark, z=z)


def strip(ax, x, y, n, c, colors, vertical=False, ec="#ffffff", z=3.0):
    """n square cells of side c: a vector or a sequence of tokens."""
    for i in range(n):
        col = colors if isinstance(colors, str) else colors[i % len(colors)]
        ax.add_patch(Rectangle((x, y + i * c) if vertical else (x + i * c, y), c, c, fc=col, ec=ec, lw=0.7, zorder=z))


def bars(ax, x, y, w, h, vals, color, hi=None, hi_color=None, z=3.0):
    """Mini bar chart on a baseline: a distribution over ranks or classes."""
    n, vmax = len(vals), max(vals)
    bw = w / n
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x + i * bw + bw * 0.14, y), bw * 0.72, h * v / vmax, fc=hi_color if i == hi else color, ec="none", zorder=z))
    ax.plot([x - 0.3, x + w + 0.3], [y, y], color=INK2, lw=0.8, zorder=z, solid_capstyle="butt")


def heat(ax, x, y, w, h, M, c0, c1, z=3.0, ec="#ffffff"):
    """Matrix drawn as a grid of cells; values in 0..1 are mixed from colour c0 to colour c1."""
    M = np.asarray(M, float)
    R, C = M.shape
    cw, ch = w / C, h / R
    for r in range(R):
        for c in range(C):
            ax.add_patch(Rectangle((x + c * cw, y + h - (r + 1) * ch), cw, ch, fc=hexmix(c0, c1, float(M[r, c])), ec=ec, lw=0.6, zorder=z))


def node(ax, x, y, r, s, ec, fc="#ffffff", size=11):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=1.3, zorder=4))
    txt(ax, x, y, s, size=size, color=ec, weight="bold")


def arrow(ax, p0, p1, color=INK2, lw=1.3, ls="-", z=1.5, head=9):
    if ls == "-":
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))
        return
    d = np.subtract(p1, p0)
    u = d / np.hypot(*d)
    ax.plot([p0[0], p1[0] - u[0] * 1.5], [p0[1], p1[1] - u[1] * 1.5], color=color, lw=lw, ls=ls, zorder=z, dash_capstyle="butt")
    ax.add_patch(FancyArrowPatch(tuple(np.subtract(p1, u * 1.6)), p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, zorder=z, shrinkA=0, shrinkB=0))


def route(ax, pts, color=INK2, lw=1.3, ls="-", z=1.5, head=9, tip=True):
    """Elbow connector through pts; arrow head on the last segment unless tip is False."""
    last = pts if not tip else pts[:-1]
    ax.plot([p[0] for p in last], [p[1] for p in last], color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="round", solid_capstyle="round")
    if tip:
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z, head=head)


def icon_sigmoid(ax, x, y, s, color):
    t = np.linspace(-5, 5, 50)
    ax.plot([x, x + s], [y + s * 0.08] * 2, color=AXIS, lw=0.8, zorder=4)
    ax.plot(x + (t + 5) / 10 * s, y + s * 0.08 + s * 0.84 / (1 + np.exp(-1.3 * t)), color=color, lw=1.7, zorder=4.1, solid_capstyle="round")


def icon_tree(ax, x, y, s, color):
    pts = [(0.5, 0.93), (0.24, 0.52), (0.76, 0.52), (0.08, 0.09), (0.38, 0.09), (0.62, 0.09), (0.92, 0.09)]
    for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        ax.plot([x + pts[a][0] * s, x + pts[b][0] * s], [y + pts[a][1] * s, y + pts[b][1] * s], color=color, lw=1.1, zorder=4)
    for i, (u, v) in enumerate(pts):
        ax.add_patch(Circle((x + u * s, y + v * s), s * 0.085, fc=color if i < 3 else "#ffffff", ec=color, lw=1.0, zorder=4.1))


def icon_set(ax, x, y, s, color, tint):
    """Two games (rows of move tokens) pooled into one vector."""
    c = s / 5.6
    for k, yy in enumerate((y + s - c, y + s - 2.35 * c)):
        strip(ax, x, yy, 5, c, [tint, hexmix(tint, color, 0.35)][k % 2:] + [tint], ec=color, z=4)
    ax.plot([x + 2.5 * c] * 2, [y + s - 2.5 * c, y + 1.45 * c], color=color, lw=1.1, zorder=4)
    ax.add_patch(Polygon([(x + 2.5 * c - 0.45, y + 1.75 * c), (x + 2.5 * c + 0.45, y + 1.75 * c), (x + 2.5 * c, y + 1.2 * c)], closed=True, fc=color, ec=color, zorder=4))
    strip(ax, x + 1.0 * c, y, 3, c, color, ec="#ffffff", z=4)


def fig_architecture():
    fig, ax = canvas(7.8, 8.4)
    soft = hexmix(BLUE, "#ffffff", 0.55)
    # =========================================================================== a: training
    rbox(ax, 0.6, 55.6, 76.8, 27.8, "#fbfbfb", GRID, lw=1.0, r=1.2, z=0.5)
    txt(ax, 2.4, 81.0, "a", size=12, weight="bold", ha="left")
    txt(ax, 5.4, 81.0, "Training", size=11, weight="bold", ha="left")
    arrow(ax, (46.0, 81.0), (50.6, 81.0)); txt(ax, 51.4, 81.0, "trains", size=7.8, color=INK2, ha="left")
    arrow(ax, (58.6, 81.0), (63.2, 81.0), ls=DASH); txt(ax, 64.0, 81.0, "scores games", size=7.8, color=INK2, ha="left")
    for xd in (38.0, 59.8):
        ax.plot([xd, xd], [57.4, 78.4], color=GRID, lw=1.0, zorder=1)
    # ---- 1: fine-tuning, cross-fitted
    txt(ax, 2.6, 77.0, "1  Fine-tune HumanSL, 2-fold cross-fit", size=9.0, weight="bold", color=BLUE, ha="left")
    for x0, t in ((3.0, "3,488 players"), (19.7, "3,489 players")):
        rbox(ax, x0, 71.0, 15.5, 3.6, T_GRAY, AXIS, lw=1.0, r=0.6)
        txt(ax, x0 + 7.75, 72.8, t, size=7.8)
    for x0, xc, name in ((5.5, 10.75, "M1"), (22.2, 27.45, "M2")):
        module(ax, x0, 61.4, 10.5, 5.0, 5, T_BLUE, BLUE)
        txt(ax, xc, 59.8, name, size=8.6, weight="bold")
        arrow(ax, (xc, 71.0), (xc, 66.6))
    arrow(ax, (14.8, 66.6), (23.0, 70.9), ls=DASH)
    arrow(ax, (23.4, 66.6), (15.2, 70.9), ls=DASH)
    txt(ax, 19.1, 57.5, "rank input → 10 classes · loss: move cross-entropy", size=7.8, color=INK2)
    # ---- 2: heads
    txt(ax, 39.6, 77.0, "2  Train the heads", size=9.0, weight="bold", color=AQUA, ha="left")
    for x0, k in ((41.6, 2), (47.2, 3), (52.8, 4)):
        boards(ax, x0, 71.2, 3.2, k=k, d=0.5)
    txt(ax, 48.9, 69.5, "random 5–20-game questions", size=7.6, color=INK2)
    arrow(ax, (48.9, 68.5), (48.9, 66.6))
    for x0, icon in ((40.6, icon_sigmoid), (46.2, icon_tree), (51.8, None)):
        rbox(ax, x0, 61.4, 5.4, 5.0, T_AQUA, AQUA, lw=1.1, r=0.6)
        if icon:
            icon(ax, x0 + 0.9, 62.1, 3.6, AQUA)
    icon_set(ax, 52.7, 62.1, 3.6, AQUA, "#ffffff")
    txt(ax, 48.9, 57.5, "loss: class cross-entropy", size=7.8, color=INK2)
    # ---- 3: pool
    txt(ax, 61.4, 77.0, "3  Fit the pool", size=9.0, weight="bold", color=ORANGE, ha="left")
    rbox(ax, 61.6, 71.0, 14.6, 3.6, T_GRAY, AXIS, lw=1.0, r=0.6)
    txt(ax, 68.9, 72.8, "880 held-out players", size=7.6)
    arrow(ax, (68.9, 71.0), (68.9, 66.6))
    txt(ax, 69.8, 68.8, "out-of-fold\nposteriors", size=7.2, color=INK2, ha="left")
    node(ax, 68.9, 63.9, 2.6, "Σ", ORANGE)
    txt(ax, 68.9, 57.5, "weights ≥ 0", size=7.8, color=INK2)
    # =========================================================================== b: inference
    rbox(ax, 0.6, 0.6, 76.8, 53.0, "#fbfbfb", GRID, lw=1.0, r=1.2, z=0.5)
    txt(ax, 2.4, 51.0, "b", size=12, weight="bold", ha="left")
    txt(ax, 5.4, 51.0, "Inference", size=11, weight="bold", ha="left")
    module(ax, 52.6, 50.0, 3.2, 2.0, 2, T_BLUE, BLUE, frozen=True); txt(ax, 56.6, 51.0, "frozen", size=7.8, color=INK2, ha="left")
    module(ax, 64.0, 50.0, 3.2, 2.0, 2, T_BLUE, BLUE); txt(ax, 68.0, 51.0, "trained", size=7.8, color=INK2, ha="left")
    # ---- question
    boards(ax, 4.0, 36.4, 8.0, k=4, d=0.9, mark=(2, 2, BLUE))
    txt(ax, 9.3, 34.2, "question", size=8.8, weight="bold")
    txt(ax, 9.3, 32.2, "5–20 games", size=7.8, color=INK2)
    route(ax, [(15.6, 40.4), (20.5, 40.4)], tip=False)
    route(ax, [(20.5, 40.4), (20.5, 45.0), (24.4, 45.0)])
    route(ax, [(20.5, 40.4), (20.5, 35.2), (24.4, 35.2)])
    # ---- the two HumanSL models and what they return for one move
    module(ax, 25.0, 42.4, 14.0, 5.2, 6, T_BLUE, BLUE, frozen=True)
    txt(ax, 32.0, 40.8, "HumanSL (frozen)", size=8.2)
    module(ax, 25.0, 32.6, 14.0, 5.2, 6, T_BLUE, BLUE)
    txt(ax, 32.0, 31.0, "HumanSL fine-tuned (M1, M2)", size=8.2)
    arrow(ax, (39.4, 45.0), (44.2, 45.0)); arrow(ax, (39.4, 35.2), (44.2, 35.2))
    v17 = [np.exp(-((i - 11) / 4.4) ** 2) + 0.14 for i in range(17)]
    v10 = [np.exp(-((i - 6) / 2.4) ** 2) + 0.14 for i in range(10)]
    bars(ax, 45.0, 43.0, 17.0, 4.0, v17, soft, hi=11, hi_color=BLUE)
    txt(ax, 45.2, 42.0, "18k", size=7.2, color=INK2, ha="left"); txt(ax, 61.8, 42.0, "9d", size=7.2, color=INK2, ha="right")
    txt(ax, 53.5, 48.2, "log p(move | rank)", size=8.0)
    bars(ax, 45.0, 33.2, 17.0, 4.0, v10, soft, hi=6, hi_color=BLUE)
    txt(ax, 45.2, 32.2, "D", size=7.2, color=INK2, ha="left"); txt(ax, 61.8, 32.2, "6D", size=7.2, color=INK2, ha="right")
    txt(ax, 53.5, 38.4, "log p(move | class)", size=8.0)
    route(ax, [(62.6, 45.0), (65.5, 45.0), (65.5, 29.6), (16.0, 29.6)], tip=False)
    route(ax, [(62.6, 35.2), (65.5, 35.2)], tip=False)
    txt(ax, 66.7, 40.1, "for every move\nof both players", size=7.6, color=INK2, ha="left")
    # ---- heads
    heads = ((6.5, "logistic\nregression", None, icon_sigmoid), (29.5, "LightGBM", "boosted trees", icon_tree),
             (52.5, "set model", "Transformer\n+ DeepSets", None))
    for x0, name, sub, icon in heads:
        xc = x0 + 9.5
        arrow(ax, (xc, 29.6), (xc, 27.2))
        rbox(ax, x0, 18.6, 19.0, 8.4, T_AQUA, AQUA, lw=1.2, r=0.9)
        rbox(ax, x0 + 1.3, 20.1, 5.4, 5.4, "#ffffff", AQUA, lw=0.9, r=0.5, z=2.5)
        if icon:
            icon(ax, x0 + 2.2, 21.0, 3.6, AQUA)
        else:
            icon_set(ax, x0 + 2.2, 21.0, 3.6, AQUA, T_AQUA)
        if sub:
            txt(ax, x0 + 12.9, 24.6, name, size=8.6, weight="bold")
            txt(ax, x0 + 12.9, 21.6 if "\n" in sub else 22.0, sub, size=7.6, color=INK2)
        else:
            txt(ax, x0 + 12.9, 22.8, name, size=8.6, weight="bold")
        ax.plot([xc, xc], [18.6, 15.8], color=INK2, lw=1.3, zorder=1.5)
    ax.plot([16.0, 62.0], [15.8, 15.8], color=INK2, lw=1.3, zorder=1.5, solid_capstyle="round")
    txt(ax, 27.5, 17.0, "posteriors over the 10 classes", size=7.6, color=INK2)
    # ---- pool, decision, answer
    arrow(ax, (16.0, 15.8), (16.0, 12.0))
    node(ax, 16.0, 9.3, 2.6, "Σ", ORANGE)
    txt(ax, 16.0, 5.0, "log-linear pool", size=8.2); txt(ax, 16.0, 3.2, "weights ≥ 0", size=7.6, color=INK2)
    arrow(ax, (18.8, 9.3), (24.4, 9.3))
    post = [0.02, 0.03, 0.05, 0.08, 0.13, 0.22, 0.30, 0.11, 0.04, 0.02]
    bars(ax, 25.2, 6.6, 16.0, 6.0, post, hexmix(ORANGE, "#ffffff", 0.55), hi=6, hi_color=ORANGE)
    txt(ax, 25.4, 5.5, "D", size=7.2, color=INK2, ha="left"); txt(ax, 41.0, 5.5, "6D", size=7.2, color=INK2, ha="right")
    txt(ax, 33.2, 3.4, "pooled posterior", size=8.2)
    arrow(ax, (42.2, 9.3), (47.4, 9.3))
    U = [[1.0 if i == j else (0.33 if abs(i - j) == 1 else 0.0) for j in range(6)] for i in range(6)]
    heat(ax, 48.2, 6.0, 7.0, 7.0, U, "#ffffff", VIOLET, ec=hexmix(VIOLET, "#ffffff", 0.75))
    ax.add_patch(Rectangle((48.2, 6.0), 7.0, 7.0, fc="none", ec=VIOLET, lw=1.1, zorder=3.5))
    txt(ax, 51.7, 4.4, "Bayes decision", size=8.2); txt(ax, 51.7, 2.6, "max expected score", size=7.6, color=INK2)
    arrow(ax, (56.0, 9.5), (61.2, 9.5))
    rbox(ax, 62.0, 6.6, 9.5, 5.8, "#ffffff", INK, lw=1.4, r=0.9)
    txt(ax, 66.75, 9.5, "3D", size=13, weight="bold")
    txt(ax, 66.75, 4.4, "rank class", size=8.2)
    save(fig, "architecture.png")


# ============================================================================================ charts
def fig_progress():
    rows = [("First-week baseline: in-domain policies + 6 rank profiles on 32 moves", 0.6677, "11/06", "ok"),
            ("Heads on engine features of every move (fit players only)", 0.7522, "11/08 16:11", "ok"),
            ("+ 7,089 more training players, set model, fine-tuned member; pool of 5", 0.7610, "11/09 00:31", "ok"),
            ("probe: pool of 8 members, class prior of the fit questions", 0.7669, "11/10 22:39", "probe"),
            ("probe: answers forced to equal class counts", 0.7238, "11/10 22:39", "bad"),
            ("probe: pool with head H3s, uniform class prior", 0.7638, "11/10 22:39", "probe"),
            ("probe: pool of 8 members, uniform class prior", 0.7597, "11/10 22:39", "probe"),
            ("probe: geometric mean of the pools, uniform class prior", 0.7644, "11/10 22:39", "probe"),
            ("All 14 members, non-negative pool, natural prior: final file", 0.7685, "11/11 11:36", "ok"),
            ("check: correction for players far stronger than their opponents", 0.7676, "11/12 10:57", "bad"),
            ("check: learned version of the same correction", 0.7651, "11/13 20:17", "bad"),
            ("final file uploaded again (the counted submission)", 0.7685, "11/13 20:20", "ok")]
    fig, ax = plt.subplots(figsize=(10.4, 4.7))
    ys = list(range(len(rows)))[::-1]
    main = [(v, y) for (_n, v, _d, k), y in zip(rows, ys) if k == "ok"]
    ax.plot([m[0] for m in main], [m[1] for m in main], color=BLUE, lw=1.6, zorder=2)
    for (name, v, d, kind), y in zip(rows, ys):
        if kind == "ok":
            ax.plot([v], [y], marker="o", ms=6.5, color=BLUE, mec="white", mew=1.2, zorder=3)
        elif kind == "probe":
            ax.plot([v], [y], marker="D", ms=5.6, color=ORANGE, mec="white", mew=1.1, zorder=3)
        else:
            ax.plot([v], [y], marker="X", ms=8.5, color=RED, mec="white", mew=1.0, zorder=3)
        first = name.startswith("First-week")
        ax.text(v - 0.0035 if first else v + 0.0035, y, f"{v:.4f}", va="center", ha="right" if first else "left", fontsize=8.4,
                fontweight="bold" if "final file" in name else "normal")
        ax.text(0.8095, y, d, va="center", ha="right", fontsize=7.6, color=INK2)
    # the counted file on the Private board: same file, the other 400 test questions (no other file has a Private score)
    ax.plot([PRIVATE, rows[-1][1]], [ys[-1], ys[-1]], color=AXIS, lw=1.2, ls=(0, (2, 2)), zorder=1)
    ax.plot([PRIVATE], [ys[-1]], marker="o", ms=6.5, mfc="white", mec=BLUE, mew=1.6, zorder=3)
    ax.text(PRIVATE - 0.0035, ys[-1], f"Private {PRIVATE:.4f}", va="center", ha="right", fontsize=8.4, fontweight="bold")
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8.3, color=INK)
    for i, r in enumerate(rows):
        if r[3] != "ok":
            ax.get_yticklabels()[i].set_color(INK2)
    ax.set_xlim(0.648, 0.81); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78])
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.text(0.8095, len(rows) - 0.35, "upload (UTC+8)", va="bottom", ha="right", fontsize=7.6, color=INK2)
    ax.plot([], [], marker="o", color=BLUE, ms=6.5, mec="white", lw=1.6, label="submitted versions")
    ax.plot([], [], marker="D", color=ORANGE, ms=5.6, mec="white", lw=0, label="probes of one evening (pools and class priors)")
    ax.plot([], [], marker="X", color=RED, ms=8.5, mec="white", lw=0, label="did not help, withdrawn")
    ax.plot([], [], marker="o", ms=6.5, mfc="white", mec=BLUE, mew=1.6, lw=0, label="counted file on the Private board\n(the other 400 test questions)")
    ax.legend(loc="center left", frameon=False, fontsize=8.0, bbox_to_anchor=(0.0, 0.33))
    ax.set_xlabel("Leaderboard score")
    ax.set_title("Public score of every uploaded file, and the Private score of the counted file")
    save(fig, "public_progress.png")


def fig_members():
    # (label, out-of-fold score as it enters the pool, weight in the final fit, group)
    rows = [("first-week baseline (reference)", 0.6508, 0.0, "ref"),
            ("A   logistic regression", 0.7381, 0.0, "r1"), ("B   LightGBM", 0.7427, 0.0, "r1"), ("D   set model", 0.7413, 0.0, "r1"),
            ("first fine-tuned model, 84 features", 0.7257, 0.0, "r1"),
            ("A3  logistic regression", 0.7411, 0.1048, "r2"), ("B3  LightGBM", 0.7422, 0.0, "r2"), ("D3  set model", 0.7391, 0.0, "r2"),
            ("H3  cross-fitted fine-tuned features", 0.7603, 0.0, "r2"),
            ("HB  LightGBM, fine-tuned features", 0.7495, 0.3098, "r3"), ("HJ  LightGBM, both feature sets", 0.7466, 0.2335, "r3"),
            ("HD  set model, both inputs", 0.7451, 0.3038, "r3"), ("H3o  opponent evidence: even games only", 0.7437, 0.0049, "r3"),
            ("H3s  opponent evidence: colour shift", 0.7630, 0.0717, "r3"),
            ("Pool of the 14 members (final system)", 0.7637, None, "pool")]
    groups = {"r1": "first round: 2 expansion slices", "r2": "first round: 4 expansion slices", "r3": "second round: 4 expansion slices"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 5.2), gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.04}, sharey=True)
    ys = list(range(len(rows)))[::-1]
    for y, (name, v, w, g) in zip(ys, rows):
        c = INK if g == "pool" else (INK2 if g == "ref" else BLUE)
        ax.plot([0.64, v], [y, y], color=GRID, lw=1.0, zorder=1)
        ax.plot([v], [y], marker="s" if g == "pool" else "o", ms=7.5 if g == "pool" else 6.5, color=c, mec="white", mew=1.2, zorder=3)
        ax.text(v + 0.0035, y, f"{v:.4f}", va="center", ha="left", fontsize=8.3, fontweight="bold" if g == "pool" else "normal")
        if w is not None:
            if w > 1e-9:
                bx.barh(y, w, 0.58, color=ORANGE, zorder=3)
                bx.text(w + 0.008, y, f"{w:.3f}", va="center", ha="left", fontsize=8.3)
            else:
                bx.text(0.008, y, "0", va="center", ha="left", fontsize=8.3, color=INK2)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8.3, color=INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    for ya in (13.5, 9.5, 5.5, 0.5):
        for a in (ax, bx):
            a.axhline(ya, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=0)
    for yc, key in ((11.5, "r1"), (7.5, "r2"), (2.5, "r3")):
        ax.text(0.642, yc, groups[key], fontsize=7.4, color=INK2, va="center", ha="left")
    ax.set_xlim(0.64, 0.79); ax.set_xticks([0.64, 0.68, 0.72, 0.76]); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Out-of-fold score on the 4,567 fit questions")
    ax.set_title("Single heads and the pool")
    bx.set_xlim(0, 0.4); bx.set_xticks([0, 0.1, 0.2, 0.3]); bx.xaxis.grid(True, color=GRID, lw=0.8); bx.set_axisbelow(True)
    bx.tick_params(length=0); bx.spines["bottom"].set_visible(False); bx.spines["left"].set_visible(False)
    bx.set_xlabel("Weight in the final pool (fitted, non-negative)")
    bx.set_title("Pool weights")
    save(fig, "members.png")


def fig_games():
    n = [1, 2, 3, 5, 10, 15, 20, 30, 40, 80]
    v = [.556, .624, .648, .700, .759, .779, .794, .815, .823, .839]
    lo = [.541, .610, .634, .687, .746, .767, .783, .805, .812, .828]
    hi = [.572, .639, .662, .713, .771, .791, .805, .827, .834, .850]
    exact = [.413, .476, .497, .559, .637, .662, .684, .715, .727, .751]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.75, 1], "wspace": 0.2})
    ax.axvspan(5, 20, color=T_GRAY, zorder=0)
    ax.text(10, 0.888, "sizes of the test questions", ha="center", va="top", fontsize=8, color=INK2)
    ax.fill_between(n, lo, hi, color=T_BLUE, zorder=1, lw=0)
    ax.plot(n, v, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.1, zorder=3, label="competition metric (95 % interval)")
    ax.plot(n, exact, color=AQUA, lw=2, marker="D", ms=5.2, mec="white", mew=1.1, zorder=3, label="share of exact answers")
    shift = {30: 0.93, 40: 1.08}       # keep the labels of 30 and 40 games apart on the log axis
    for x, y in zip(n, v):
        ax.text(x * shift.get(x, 1.0), y + 0.017, f"{y:.3f}", ha="center", va="bottom", fontsize=7.8)
    for x, y in zip(n, exact):
        ax.text(x * shift.get(x, 1.0), y - 0.02, f"{y:.3f}", ha="center", va="top", fontsize=7.8, color=INK2)
    ax.set_xscale("log"); ax.set_xticks(n); ax.set_xticklabels([str(k) for k in n]); ax.minorticks_off()
    ax.set_xlim(0.88, 92); ax.set_ylim(0.36, 0.9)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("games of one player used for a prediction (log scale)"); ax.set_ylabel("score")
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)
    ax.set_title("A simple head on 2,660 players with 80 games:\nthe score keeps rising with the number of games", fontsize=9.2)
    sizes = [5, 10, 15, 20]
    final, base = [0.7311, 0.7562, 0.7869, 0.8149], [0.607, 0.653, 0.687, 0.691]
    bx.plot(range(4), final, color=BLUE, lw=2, marker="o", ms=6.5, mec="white", mew=1.1, zorder=3, label="final pool")
    bx.plot(range(4), base, color=INK2, lw=2, marker="s", ms=5.8, mec="white", mew=1.1, zorder=3, label="first-week baseline")
    for i in range(4):
        bx.text(i, final[i] + 0.017, f"{final[i]:.3f}", ha="center", va="bottom", fontsize=7.8)
        bx.text(i, base[i] - 0.02, f"{base[i]:.3f}", ha="center", va="top", fontsize=7.8, color=INK2)
    bx.set_xticks(range(4)); bx.set_xticklabels([str(s) for s in sizes]); bx.set_xlim(-0.45, 3.45); bx.set_ylim(0.36, 0.9)
    bx.yaxis.grid(True, color=GRID, lw=0.8); bx.set_axisbelow(True); bx.tick_params(length=0); bx.spines["left"].set_visible(False)
    bx.set_xlabel("games in the question")
    bx.legend(loc="lower right", frameon=False, fontsize=8.0)
    bx.set_title("Our systems on the fit questions\n(out-of-fold competition metric)", fontsize=9.2)
    save(fig, "games_curve.png")


def fig_finetune():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.0), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
    names = ["HumanSL, original weights\n(classes mapped to the profiles 7k … 3d)", "ResNet with 10 rank-conditioned policies,\ntrained from scratch on the competition games",
             "HumanSL fine-tuned on the 10 classes\n(setting F2, 2 epochs)"]
    vals, cols = [0.4046, 0.483, 0.6205], [INK2, INK2, BLUE]
    ys = [2, 1, 0]
    ax.barh(ys, vals, 0.42, color=cols, zorder=3)
    for y, val in zip(ys, vals):
        ax.text(val + 0.01, y, f"{val:.3f}", va="center", ha="left", fontsize=8.6, fontweight="bold" if y == 0 else "normal")
    ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=8.0, color=INK); ax.set_xlim(0, 0.75); ax.set_xticks([0, 0.2, 0.4, 0.6]); ax.set_ylim(-0.5, 2.5)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("validation score: 600 questions of 150 players,\nanswer = class with the highest move likelihood")
    ax.set_title("Fine-tuning turns HumanSL into a rank model", fontsize=9.2)
    ep = [0.5, 1.0, 1.5, 2.0]
    runs = [("F1  lr 3e-5", [0.6134, 0.6188, 0.6152, 0.6112], AQUA, "D", 0.6112 - 0.0012), ("F2  lr 1e-4  (selected)", [0.6086, 0.6117, 0.6099, 0.6205], BLUE, "o", 0.6205),
            ("F3  lr 3e-5, target moves only", [0.6014, 0.6125, 0.6188, 0.6159], ORANGE, "s", 0.6159 + 0.0008)]
    for name, v, c, m, ylab in runs:
        bx.plot(ep, v, color=c, lw=2, marker=m, ms=6.2, mec="white", mew=1.1, zorder=3)
        bx.text(2.07, ylab, name, va="center", ha="left", fontsize=8.0, color=INK, fontweight="bold" if "selected" in name else "normal")
    bx.set_xlim(0.38, 3.25); bx.set_xticks(ep); bx.set_ylim(0.596, 0.626); bx.set_yticks([0.60, 0.61, 0.62])
    bx.yaxis.grid(True, color=GRID, lw=0.8); bx.set_axisbelow(True); bx.tick_params(length=0); bx.spines["left"].set_visible(False)
    bx.set_xlabel("fine-tuning epochs (evaluated every half epoch)")
    bx.set_title("Three settings (zoomed axis)", fontsize=9.2)
    save(fig, "finetune_curve.png")


def fig_forest():
    # (label, gain, lo, hi, adopted)
    rows = [("Head on cross-fitted fine-tuned features (H3) vs the first fine-tuned member", 0.0304, 0.0185, 0.0423, True),
            ("Pooling heads A, B, D together vs pooling only the best head", 0.0156, 0.0070, 0.0241, True),
            ("Final pool with the natural class prior vs the pool of five", 0.0098, 0.0023, 0.0170, True),
            ("+ member from opponent-matching features (opponent linkage)", 0.0041, -0.0013, 0.0091, False),
            ("Averaging three fine-tuned models instead of two", 0.0016, -0.0020, 0.0053, False),
            ("Unconstrained pool of all 14 members vs the pool of five", 0.0001, -0.0069, 0.0069, False),
            ("Question-level temperature from the spread of a player's games", 0.0000, -0.0010, 0.0010, False),
            ("Robust statistics (clipping, trimming, outlier games)", -0.0001, -0.0005, 0.0003, False),
            ("Head with game-outcome covariates", -0.0005, -0.0040, 0.0031, False),
            ("Second pool on four expansion slices vs the pool of five", -0.0009, -0.0060, 0.0041, False),
            ("Discriminative (class-ratio) fine-tuning of HumanSL", -0.0035, -0.0090, 0.0020, False),
            ("Colour × handicap-share tilt of the pooled posterior", -0.0040, -0.0075, -0.0007, False),
            ("Token encoder supervised with external rank labels", -0.0059, -0.0144, 0.0020, False),
            ("Rank posterior from the Task 1 style embeddings", -0.0063, -0.0134, 0.0007, False),
            ("Statistics split by won / lost games", -0.0077, -0.0126, -0.0029, False),
            ("Ordinal (cumulative-logit) head", -0.0161, -0.0245, -0.0080, False)]
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    ys = list(range(len(rows)))[::-1]
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)
    for y, (name, g, lo, hi, ok) in zip(ys, rows):
        c = BLUE if ok else ORANGE
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot([g], [y], marker="o" if ok else "D", ms=6.5 if ok else 5.5, color=c, mec="white", mew=1.1, zorder=3)
        ax.text(0.0535, y, f"{g:+.4f}", va="center", ha="right", fontsize=8, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=8.2, color=INK)
    ax.set_xlim(-0.03, 0.054); ax.set_xticks([-0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04]); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    ax.plot([], [], marker="o", color=BLUE, ms=6.5, mec="white", lw=2, label="adopted (part of the route to the final system)")
    ax.plot([], [], marker="D", color=ORANGE, ms=5.5, mec="white", lw=2, label="not adopted")
    ax.legend(loc="lower right", frameon=False, fontsize=8.2, bbox_to_anchor=(0.9, 0.0))
    ax.set_xlabel("Paired gain on the fit questions vs the reference of that experiment (95 % bootstrap interval over players)")
    ax.set_title("Successful and unsuccessful experiments")
    save(fig, "experiments_forest.png")


CONF = [[374, 86, 6, 2, 0, 0, 0, 0, 0, 0], [76, 345, 90, 3, 0, 0, 0, 0, 0, 0], [1, 91, 395, 109, 0, 1, 0, 2, 1, 1],
        [0, 0, 110, 562, 70, 29, 5, 0, 0, 0], [0, 0, 0, 110, 116, 76, 16, 1, 0, 0], [0, 0, 0, 43, 66, 210, 63, 12, 3, 2],
        [0, 0, 3, 4, 12, 88, 191, 106, 2, 0], [0, 0, 0, 0, 1, 9, 99, 224, 53, 3], [0, 0, 0, 2, 0, 3, 2, 53, 276, 35],
        [0, 0, 0, 0, 0, 0, 0, 2, 56, 266]]


def fig_confusion():
    c = np.asarray(CONF, float)
    share = c / c.sum(1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe3fb", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.7), gridspec_kw={"width_ratios": [1.12, 1], "wspace": 0.24})
    ax.imshow(share, cmap=cmap, vmin=0, vmax=0.85, aspect="equal")
    for i in range(10):
        for j in range(10):
            if share[i, j] >= 0.015:
                ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=7.8, color="white" if share[i, j] > 0.45 else INK)
    ax.set_xticks(range(10)); ax.set_xticklabels(RANKS); ax.set_yticks(range(10)); ax.set_yticklabels(RANKS)
    ax.set_xticks(np.arange(-.5, 10, 1), minor=True); ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("answered class"); ax.set_ylabel("true class")
    ax.set_title("Out-of-fold answers of the final pool\n(% of the questions of each true class)", fontsize=9.2)
    exact = np.diag(share)
    adj = np.asarray([share[i, max(i - 1, 0):i].sum() + share[i, i + 1:i + 2].sum() for i in range(10)])
    far = 1 - exact - adj
    ys = np.arange(10)[::-1]
    bx.barh(ys, exact, 0.62, color=BLUE, zorder=3, label="exact  (score 1)", edgecolor="white", lw=1.5)
    bx.barh(ys, adj, 0.62, left=exact, color=AQUA, zorder=3, label="adjacent class  (score e⁻¹ ≈ 0.37)", edgecolor="white", lw=1.5)
    bx.barh(ys, far, 0.62, left=exact + adj, color=ORANGE, zorder=3, label="two or more classes away  (0)", edgecolor="white", lw=1.5)
    for y, e, a, f in zip(ys, exact, adj, far):
        bx.text(e / 2, y, f"{100 * e:.0f}", ha="center", va="center", fontsize=7.8, color="white")
        bx.text(e + a / 2, y, f"{100 * a:.0f}", ha="center", va="center", fontsize=7.8, color=INK)
        if f >= 0.03:
            bx.text(e + a + f / 2, y, f"{100 * f:.0f}", ha="center", va="center", fontsize=7.8, color=INK)
    bx.set_yticks(ys); bx.set_yticklabels(RANKS); bx.set_xlim(0, 1); bx.set_xticks([0, .25, .5, .75, 1.0]); bx.set_xticklabels(["0", "25", "50", "75", "100 %"])
    bx.tick_params(length=0); bx.spines["left"].set_visible(False); bx.spines["bottom"].set_visible(False)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=8.0, ncol=1)
    bx.set_title("Exact, adjacent and far answers by true class", fontsize=9.2)
    save(fig, "confusion.png")


def fig_examples():
    ok = [0.0003, 0.0287, 0.6794, 0.2875, 0.0036, 0.0003, 0.0002, 0.0, 0.0, 0.0]
    bad = [0.0, 0.0, 0.0, 0.0001, 0.0, 0.0002, 0.0004, 0.0015, 0.0502, 0.9476]
    cal = [(0.566, 0.552), (0.643, 0.662), (0.681, 0.727), (0.710, 0.693), (0.740, 0.757), (0.772, 0.760), (0.803, 0.816), (0.838, 0.810),
           (0.880, 0.880), (0.968, 0.981)]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5), gridspec_kw={"width_ratios": [1, 1, 0.92], "wspace": 0.3})
    for ax, post, true, ans, title in ((axes[0], ok, 2, 2, "A typical correct question (10 games)"), (axes[1], bad, 7, 9, "The most confident miss (5 games)")):
        cols = [BLUE if i == ans else "#b9d6f7" for i in range(10)]
        ax.bar(range(10), post, 0.66, color=cols, zorder=3)
        ax.plot([true], [0.9], marker="v", ms=8, color=ORANGE, mec="white", mew=1.0, zorder=4)
        side = 1 if true < 5 else -1
        ax.text(true + 0.45 * side, 0.9, "true class", ha="left" if side > 0 else "right", va="center", fontsize=7.8, color=INK2)
        for i, p in enumerate(post):
            if p >= 0.02:
                ax.text(i, p + 0.02, f"{p:.2f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(range(10)); ax.set_xticklabels(RANKS, fontsize=7.8); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.5, 1.0])
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("pooled posterior; dark bar = answer")
    ax = axes[2]
    ax.plot([0.5, 1.0], [0.5, 1.0], color=AXIS, lw=1.0, zorder=1)
    ax.plot([c[0] for c in cal], [c[1] for c in cal], color=BLUE, lw=1.6, marker="o", ms=6, mec="white", mew=1.1, zorder=3)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0.5, 1.0); ax.set_xticks([0.6, 0.8, 1.0]); ax.set_yticks([0.6, 0.8, 1.0]); ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_xlabel("score the posterior expects"); ax.set_ylabel("score obtained")
    ax.set_title("Calibration by deciles", fontsize=9.0)
    save(fig, "examples.png")


if __name__ == "__main__":
    fig_architecture(); fig_progress(); fig_members(); fig_games(); fig_finetune(); fig_forest(); fig_confusion(); fig_examples()
