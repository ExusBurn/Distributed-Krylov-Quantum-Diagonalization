"""Figure for Experiment 2: Trotter error at fixed Krylov dimension.

Reads e2_reference.csv (written by exact_propagator_ref.py) and plots, for each nQ, the
Trotter error |E0_trot(K) - E0_prop(K)| against the number of Trotter steps n_T:
  K = 2 at every n_T (its overlap matrix is well conditioned), solid lines;
  K = 4 for n_T >= 8 only, dashed lines. At n_T <= 4 the K = 4 overlap matrix has an
  eigenvalue at or below the 1e-3 threshold for some sizes (exactly zero at n_T = 1, 2),
  so a Krylov direction is dropped and the energy is not comparable across n_T.
The Krylov error E0_prop(K) - E0_exact is printed for comparison.

Usage:  python plot_e2.py      -> fig_trotter_error.png
"""
import csv, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "e2_reference.csv"))))
    k2, k4, kry2, kry4 = defaultdict(list), defaultdict(list), {}, {}
    for r in rows:
        nq, nt = int(r["nQ"]), int(r["nT"])
        k2[nq].append((nt, abs(float(r["E0_trot_K2"]) - float(r["E0_prop_K2"]))))
        if nt >= 8:
            k4[nq].append((nt, abs(float(r["E0_trot_K4"]) - float(r["E0_prop_K4"]))))
        kry2[nq] = float(r["E0_prop_K2"]) - float(r["E0_exact"])
        kry4[nq] = float(r["E0_prop_K4"]) - float(r["E0_exact"])
    for nq in sorted(k2):
        print("nQ=%d  Krylov error K=2: %.3f  K=4: %.3f  Trotter error at n_T=4, K=2: %.1e"
              % (nq, kry2[nq], kry4[nq], dict(k2[nq])[4]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    from matplotlib.lines import Line2D
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for c, nq in zip(colors, sorted(k2)):
        x, y = zip(*sorted(k2[nq]))
        ax.loglog(x, y, "o-", ms=3.5, color=c)
        if k4[nq]:
            x, y = zip(*sorted(k4[nq]))
            ax.loglog(x, y, "s--", ms=3.5, color=c, mfc="white")
    # n_T^-2 guide next to the K = 4 curves (second-order Trotter)
    xs = [8, 32]
    ax.loglog(xs, [2.4e-2 * (x / 8.0) ** -2 for x in xs], ":", color="gray", lw=1.2)
    ax.text(14, 2.4e-2 * (14 / 8.0) ** -2 * 1.4, r"$\propto n_T^{-2}$", color="gray", fontsize=8)
    ax.axvline(4, color="gray", lw=0.6, alpha=0.5)
    ax.text(4.25, 2e-7, "used in\nthe paper", color="gray", fontsize=7, va="bottom")
    ax.set_xlabel("Trotter steps $n_T$")
    ax.set_ylabel(r"$|E_0^{\mathrm{Trot}}(K)-E_0^{\mathrm{exact}}(K)|$")
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    handles = [Line2D([], [], color=c, marker="o", ms=3.5, label="$n_Q=%d$" % nq)
               for c, nq in zip(colors, sorted(k2))]
    handles += [Line2D([], [], color="k", ls="-", label="$K=2$"),
                Line2D([], [], color="k", ls="--", marker="s", mfc="white", ms=3.5, label="$K=4$")]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="lower left", ncol=1)
    fig.tight_layout()
    out = os.path.join(HERE, "fig_trotter_error.png")
    fig.savefig(out, dpi=300)
    fig.savefig(out.replace(".png", ".pdf"))
    print("wrote", out, "and .pdf")


if __name__ == "__main__":
    main()
