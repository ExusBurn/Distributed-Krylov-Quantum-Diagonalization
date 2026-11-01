"""Fig. 1 of the paper: the KQD outer loop (left) and the distributed pipeline (right).

Both panels are drawn at their printed height (3.3 in) with the fonts of plot_paper_figs.py.

Usage:  python plot_kqd_diagram.py      -> figures/fig_kqd_loop.pdf, figures/fig_pipeline.pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "savefig.dpi": 600,
})

H = 3.30                       # printed height in inches
EDGE = "#444441"
FILL = {"k0": "#FAEEDA", "k": "#E6F1FB", "toep": "#E1F5EE", "solve": "#FBEAF0",
        "frame": "#F7F7F5", "io": "#EDEDEA", "step": "#E6F1FB"}


def canvas(width):
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill, title=None, lines=(), size=7, bold_title=True):
    """Rounded box with lower-left corner (x, y); title on top, then centred lines."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fill, ec=EDGE, lw=0.6))
    rows = ([title] if title else []) + list(lines)
    n = len(rows)
    for i, t in enumerate(rows):
        yy = y + h * (n - i - 0.5) / n
        weight = "bold" if (title and i == 0 and bold_title) else "normal"
        ax.text(x + w / 2, yy, t, ha="center", va="center", fontsize=size, weight=weight)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=EDGE, mutation_scale=6,
                                shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote figures/%s.pdf and .png" % name)


# ---------- left: the KQD outer loop ----------
W = 1.50
fig, ax = canvas(W)
ax.add_patch(FancyBboxPatch((0.03, 0.03), W - 0.06, H - 0.06,
                            boxstyle="round,pad=0,rounding_size=0.06", fc=FILL["frame"],
                            ec=EDGE, lw=0.6))
ax.text(W / 2, H - 0.17, "Outer loop over", ha="center", va="center", fontsize=7.5, weight="bold")
ax.text(W / 2, H - 0.32, r"$k = 0, \ldots, K-1$", ha="center", va="center", fontsize=7.5)

bx, bw, bh, gap = 0.12, W - 0.24, 0.56, 0.14
tops = [H - 0.46 - i * (bh + gap) for i in range(4)]
box(ax, bx, tops[0] - bh, bw, bh, FILL["k0"], r"$k = 0$",
    ["closed form", r"$S(0) = 1$", r"$H(0) = \langle\psi_0|H|\psi_0\rangle$"])
box(ax, bx, tops[1] - bh, bw, bh, FILL["k"], r"$k = 1, \ldots, K-1$",
    ["efficient Hadamard test", r"Re, Im $S(k)$", r"Re, Im $H(k)$"])
box(ax, bx, tops[2] - bh, bw, bh, FILL["toep"], "Toeplitz assembly",
    [r"$\tilde S_{jk} = S(k-j)$", r"$\tilde H_{jk} = H(k-j)$", r"conjugate for $j > k$"])
box(ax, bx, tops[3] - bh, bw, bh, FILL["solve"], "GEVP solve",
    [r"$\tilde H\,\mathbf{c} = E\,\tilde S\,\mathbf{c}$", "lowest eigenvalue", "energy estimate"])
for i in range(3):
    arrow(ax, W / 2, tops[i] - bh, W / 2, tops[i + 1])
save(fig, "fig_kqd_loop")

# ---------- right: the distributed pipeline ----------
W = 1.58
fig, ax = canvas(W)
ax.add_patch(FancyBboxPatch((0.03, 0.03), W - 0.06, H - 0.06,
                            boxstyle="round,pad=0,rounding_size=0.06", fc=FILL["frame"],
                            ec=EDGE, lw=0.6))
m, cw = 0.10, 0.40                       # side margin, column width
cx = [m + cw / 2 + i * ((W - 2 * m - cw) / 2) for i in range(3)]

box(ax, m, 0.12, W - 2 * m, 0.30, FILL["io"], None,
    ["inputs", r"$n_Q,\ J_X,\ J_Y,\ J_Z,\ K,\ n_T$"], size=6.5)
box(ax, m, 0.56, W - 2 * m, 0.30, FILL["k0"], None,
    ["rank 0", r"$S(0)$, $H(0)$ in closed form"], size=6.5)
arrow(ax, W / 2, 0.42, W / 2, 0.56)

y_lab = 1.00
steps = [("prepare", [r"$|\Psi\rangle$"]), ("Trotter", ["evolution"]),
         ("measure", [r"$S(k)$, $H(k)$"])]
sh, sg = 0.38, 0.15                      # step height, gap
y0 = y_lab + 0.14
for i, c in enumerate(cx):
    ax.text(c, y_lab, r"$k = %d$" % (i + 1), ha="center", va="center", fontsize=7, style="italic")
    for j, (t, ls) in enumerate(steps):
        yb = y0 + j * (sh + sg)
        box(ax, c - cw / 2, yb, cw, sh, FILL["step"], None, [t] + ls, size=6.2)
        if j < 2:
            arrow(ax, c, yb + sh, c, yb + sh + sg)
    arrow(ax, c, 0.86, c, y_lab - 0.08)

y_top = y0 + 3 * sh + 2 * sg
y_bar = y_top + 0.16
ax.plot([cx[0], cx[2]], [y_bar, y_bar], color=EDGE, lw=0.6)
for c in cx:
    ax.plot([c, c], [y_top, y_bar], color=EDGE, lw=0.6)
box(ax, m, y_bar + 0.16, W - 2 * m, 0.34, FILL["solve"], None,
    ["gather on rank 0", "assemble and solve GEVP"], size=6.5)
arrow(ax, W / 2, y_bar, W / 2, y_bar + 0.16)
save(fig, "fig_pipeline")
