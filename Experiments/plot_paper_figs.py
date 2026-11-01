"""Camera-ready figures for the paper, drawn at their printed size so the fonts stay legible.

  fig_convergence   Krylov convergence at nQ = 15 (emulator and CUDA-Q, same matrix elements)
  fig_e1_1gpu       Experiment 1: one RTX A5000, all codes in fp64
  fig_nqsweep       Experiment 1 on three nodes (one A5000 each): emulator and CUDA-Q with the
                    Krylov indices split over 3 MPI ranks, fusion off and on (job 28037)
  fig_trotter_error Experiment 2: Trotter error at fixed K

Energies are the lowest generalised eigenvalue of the Toeplitz matrices built from the logged
first rows, with the solver settings of the emulator (1e-8 shift, overlap eigenvalues at or below
1e-3 dropped). Colours follow the existing paper figures.

Usage:  python plot_paper_figs.py      -> figures/*.png and *.pdf
"""
import csv, os, re, statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.join(HERE, "Experiment1")
E2 = os.path.join(HERE, "Experiment2")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, GREEN, AMBER, RED, PINK, GRAY = "#378ADD", "#1D9E75", "#EF9F27", "#E24B4A", "#D4537E", "#8b949e"
DKGREEN = "#0F6E56"
HALF, FULL = 1.68, 3.50        # printed widths in inches: 0.48\columnwidth and \columnwidth
HALF_H = 1.45                  # every half-width figure has the same height and margins

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.3,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5,
    "legend.handlelength": 1.8, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.2,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "legend.frameon": False, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,     # TrueType, not Type 3 (IEEE PDF eXpress)
})


def half_fig():
    """Half-column figure: same size and the same axes box for every one, so pairs align."""
    fig, ax = plt.subplots(figsize=(HALF, HALF_H))
    fig.subplots_adjust(left=0.235, right=0.965, bottom=0.215, top=0.965)
    return fig, ax


def full_fig(h=1.85, bottom=0.2):
    fig, ax = plt.subplots(figsize=(FULL, h))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=bottom, top=0.97)
    return fig, ax


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, name + "." + ext))
    plt.close(fig)
    print("wrote figures/%s.png and .pdf" % name)


# ── classical post-processing (same as the corrected solve_gen_eig) ──────────────────
def toeplitz(row, k):
    return np.array([[row[abs(i - j)] if i <= j else np.conj(row[abs(i - j)]) for j in range(k)]
                     for i in range(k)])


def lowest(h, s, thr=1e-3):
    if h.shape[0] == 1:
        return float(h[0, 0].real)
    w, v = np.linalg.eigh(s)
    p = v[:, w > thr]
    hr, sr = p.conj().T @ h @ p, p.conj().T @ s @ p
    w2, v2 = np.linalg.eigh(sr)
    sinv = (v2 / np.sqrt(w2)) @ v2.conj().T
    return float(np.linalg.eigvalsh(sinv @ hr @ sinv)[0])


def krylov_energies(fs, fh):
    return [lowest(toeplitz(fh, k), toeplitz(fs, k) + 1e-8 * np.eye(k)) for k in range(1, len(fs) + 1)]


NUM = r"([-+]?[0-9.]+(?:e[-+]?\d+)?)"
ROW = [re.compile(r"k=(\d+)\s+S=\(" + NUM + r",\s*" + NUM + r"\)\s+H=\(" + NUM + r",\s*" + NUM + r"\)"),
       re.compile(r"k=(\d+)\s+S=\(" + NUM + r"\+?" + NUM + r"j\)\s+H=\(" + NUM + r"\+?" + NUM + r"j\)")]


def first_row(path):
    fs, fh = {}, {}
    for line in open(path, encoding="utf-8", errors="replace"):
        for rx in ROW:
            m = rx.search(line)
            if m:
                k = int(m.group(1))
                fs[k] = complex(float(m.group(2)), float(m.group(3)))
                fh[k] = complex(float(m.group(4)), float(m.group(5)))
                break
    n = len(fs)
    return [fs[k] for k in range(n)], [fh[k] for k in range(n)]


def exact_e0(path):
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"exact[^:]*:\s*" + NUM, line, re.I)
        if m:
            return float(m.group(1))


def medians(name):
    by = {}
    for r in csv.DictReader(open(os.path.join(E1, name))):
        try:
            by.setdefault(int(r["nQ"]), []).append(float(r["compute_ms"]))
        except (KeyError, ValueError):
            pass
    return {nq: statistics.median(v) / 1000.0 for nq, v in by.items()}


def time_axis(ax, label="time (s)"):
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=12))
    ax.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    ax.set_ylabel(label)


# ── Fig. 2: convergence at nQ = 15 ───────────────────────────────────────────────────
emu_log = os.path.join(E1, "logs_emulator", "qkd_results_nQ15_rep1.txt")
cq_log = os.path.join(E1, "logs_cudaq_nofuse", "kqd_results_nQ15_rep1.txt")
e_emu = krylov_energies(*first_row(emu_log))
e_cq = krylov_energies(*first_row(cq_log))
e0 = exact_e0(emu_log)
print("Fig 2  emulator", ["%.6f" % x for x in e_emu], " CUDA-Q", ["%.6f" % x for x in e_cq], " exact %.6f" % e0)

# Polaris, nQ = 10, J = 1 (optimised emulator; values in the paper text), in the same figure
e_pol, e0_pol = [5.00, 2.37, 1.70, 1.42, 1.39], 1.1958

fig, ax = half_fig()
ks = range(1, len(e_emu) + 1)
ax.axhline(e0, color=AMBER, lw=1.0)
ax.axhline(e0_pol, color=AMBER, lw=1.0, ls="--")
ax.text(0.78, e0 - 0.1, "exact %.2f" % e0, fontsize=6.3, ha="left", va="top")
ax.text(0.78, e0_pol - 0.1, "exact %.2f" % e0_pol, fontsize=6.3, ha="left", va="top")
ax.plot(ks, e_emu, "-^", color=GREEN, ms=4.5, label="A5000, emulator")
ax.plot(ks, e_cq, "D", color=PINK, ms=5.5, mfc="none", mew=1.0, label="A5000, CUDA-Q")
ax.plot(range(1, 6), e_pol, "--s", color=DKGREEN, ms=3.5, label="A100, optimised")
ax.set_xticks(range(1, 6))
ax.set_xlim(0.7, 5.55)
ax.set_ylim(0.6, 5.5)
ax.set_xlabel("Krylov dimension $K$")
ax.set_ylabel("energy estimate")
ax.legend(loc="upper right")
save(fig, "fig_convergence")


# ── Experiment 1: one RTX A5000, fp64 ────────────────────────────────────────────────
STY = {"CUDA-Q, fusion off": dict(color=PINK, marker="D", ms=2.4),
       "CUDA-Q, fusion on": dict(color=PINK, marker="D", ms=2.4, ls="--", mfc="white"),
       "emulator": dict(color=GREEN, marker="^", ms=2.8),
       "optimised emulator": dict(color=DKGREEN, marker="v", ms=2.8, ls="-.")}
runs = [("e1_cudaq_nofuse_1gpu.csv", "CUDA-Q, fusion off"), ("e1_cudaq_fused_1gpu.csv", "CUDA-Q, fusion on"),
        ("e1_emulator_1gpu.csv", "emulator"), ("e1_optimised_1gpu.csv", "optimised emulator")]
fig, ax = half_fig()
data = {}
for f, lab in runs:
    d = medians(f)
    data[lab] = d
    xs = sorted(d)
    ax.semilogy(xs, [d[x] for x in xs], label=lab, **STY[lab])
off, emu, opt = data["CUDA-Q, fusion off"], data["emulator"], data["optimised emulator"]
ax.set_xticks(list(range(10, 27, 4)))
ax.set_xlabel("$n_Q$")
ax.set_ylabel("compute time")
time_axis(ax)
ax.legend(loc="upper left", handlelength=2.0, borderaxespad=0.2, labelspacing=0.2)
ax.set_ylim(0.005, 3e4)
save(fig, "fig_e1_1gpu")
print("Exp 1  emulator speed-up over CUDA-Q fusion off:",
      ", ".join("%d: %.1fx" % (n, off[n] / emu[n]) for n in (15, 20, 23, 26)),
      "| optimised:", ", ".join("%d: %.1fx" % (n, off[n] / opt[n]) for n in (20, 23, 26)))


# ── Experiment 1 on three nodes: one A5000 per node, Krylov indices over 3 MPI ranks ──
runs3 = [("e1_cudaq_mpi3_nofuse.csv", "CUDA-Q, fusion off"), ("e1_cudaq_mpi3_fused.csv", "CUDA-Q, fusion on"),
         ("e1_emulator_mpi3.csv", "emulator")]
fig, ax = half_fig()
d3 = {}
for f, lab in runs3:
    d3[lab] = medians(f)
    xs = sorted(d3[lab])
    ax.semilogy(xs, [d3[lab][x] for x in xs], label=lab, **STY[lab])
off3, on3, emu3 = d3["CUDA-Q, fusion off"], d3["CUDA-Q, fusion on"], d3["emulator"]
for n in range(18, 27, 2):     # CUDA-Q (fusion off) time over emulator time, above the CUDA-Q point
    ax.annotate("%.1f×" % (off3[n] / emu3[n]), (n, off3[n]), xytext=({18: 1, 26: -4}.get(n, 0), 4),
                textcoords="offset points", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
ax.set_xticks(list(range(18, 27, 2)))
ax.set_xlim(17.0, 26.6)
ax.set_xlabel("$n_Q$")
ax.set_ylabel("compute time")
time_axis(ax)
ax.set_ylim(0.04, 3000)
ax.legend(loc="upper left", handlelength=2.0, borderaxespad=0.2, labelspacing=0.2)
save(fig, "fig_nqsweep")
print("3 nodes  CUDA-Q off / emulator:", ", ".join("%d: %.2fx" % (n, off3[n] / emu3[n]) for n in sorted(emu3)),
      "| on / emulator:", ", ".join("%d: %.2fx" % (n, on3[n] / emu3[n]) for n in sorted(emu3)))
print("1 -> 3 GPUs at nQ = 26: emulator %.2fx, CUDA-Q off %.2fx, on %.2fx"
      % (emu[26] / emu3[26], off[26] / off3[26], data["CUDA-Q, fusion on"][26] / on3[26]))


# ── Experiment 2: Trotter error at fixed K ───────────────────────────────────────────
rows = list(csv.DictReader(open(os.path.join(E2, "e2_reference.csv"))))
k2, k4 = {}, {}
for r in rows:
    nq, nt = int(r["nQ"]), int(r["nT"])
    k2.setdefault(nq, []).append((nt, abs(float(r["E0_trot_K2"]) - float(r["E0_prop_K2"]))))
    if nt >= 8:   # at n_T <= 4 the K = 4 overlap matrix is singular or nearly so for some sizes
        k4.setdefault(nq, []).append((nt, abs(float(r["E0_trot_K4"]) - float(r["E0_prop_K4"]))))
shades = ["#9CC3EE", BLUE, "#1B4F8A"]      # one hue, light to dark with nQ
fig, ax = half_fig()
for c, nq in zip(shades, sorted(k2)):
    x, y = zip(*sorted(k2[nq]))
    ax.loglog(x, y, "-o", color=c, ms=3)
    if nq in k4:
        x, y = zip(*sorted(k4[nq]))
        ax.loglog(x, y, "--s", color=c, ms=3, mfc="white")
xs = [8, 32]
ax.loglog(xs, [2.4e-2 * (x / 8.0) ** -2 for x in xs], ":", color=GRAY, lw=1.0)
ax.text(13, 2.4e-2 * (13 / 8.0) ** -2 * 1.6, "$\\propto n_T^{-2}$", fontsize=6.5)
ax.axvline(4, color=GRAY, lw=0.6)
ax.set_xticks([1, 2, 4, 8, 16, 32])
ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
ax.minorticks_off()
ax.set_xlabel("Trotter steps $n_T$")
ax.set_ylabel("Trotter error")
handles = [Line2D([], [], color=c, marker="o", ms=3, label="$n_Q=%d$" % nq) for c, nq in zip(shades, sorted(k2))]
handles += [Line2D([], [], color="black", ls="-", label="$K=2$"),
            Line2D([], [], color="black", ls="--", marker="s", ms=3, mfc="white", label="$K=4$")]
ax.set_ylim(1e-9, 0.5)
ax.legend(handles=handles, loc="lower left", ncol=2, columnspacing=0.6, fontsize=6, handlelength=1.6, labelspacing=0.1)
save(fig, "fig_trotter_error")


# ── GPU strong scaling at nQ = 23 on the A5000 cluster: Experiment 3 (five runs, medians,
#    min-max bars), original emulator and optimised emulator with C = 1, 2, 4 ──
E3 = os.path.join(HERE, "Experiment3")
e3 = {}
for r in csv.DictReader(open(os.path.join(E3, "e3_scaling.csv"))):
    e3.setdefault((r["code"], int(r["C"]), int(r["ranks"])), []).append(float(r["compute_ms"]) / 1e3)
fig, ax = half_fig()
R = [1, 2, 3]
for (code, C), lab, c, m, ls in ((("optimised", 1), "$C=1$", BLUE, "o", "-"), (("optimised", 2), "$C=2$", GREEN, "s", "-"),
                                  (("optimised", 4), "$C=4$", AMBER, "^", "-"),
                                  (("original", 1), "original", DKGREEN, "v", "-.")):
    med = [statistics.median(e3[(code, C, n)]) for n in R]
    lo = [med[i] - min(e3[(code, C, n)]) for i, n in enumerate(R)]
    hi = [max(e3[(code, C, n)]) - med[i] for i, n in enumerate(R)]
    ax.errorbar(R, med, yerr=[lo, hi], fmt=ls + m, color=c, ms=3, capsize=1.5, elinewidth=0.6, label=lab)
    print("Exp 3  %-9s C=%d  medians %s" % (code, C, ", ".join("%.3f" % v for v in med)))
t1 = statistics.median(e3[("optimised", 1, 1)])
ax.plot(R, [t1, t1 / 2, t1 / 3], "--", color=GRAY, lw=1.0, label="ideal")
ax.set_xticks(R)
ax.set_xlim(0.85, 3.15)
ax.set_ylim(0.8, 5.8)
ax.set_xlabel("GPUs (one per node)")
ax.set_ylabel("time (s)")
ax.legend(loc="upper right", labelspacing=0.15, handlelength=1.8)
save(fig, "fig_gpu_scaling")

# ── CPU strong scaling at nQ = 23 on the A5000 cluster (data of Output_Plots/strongscaling.py) ──
cpu_data = {"16 threads": [88133, 58954, 31498], "32 threads": [86825, 58461, 31403],
            "64 threads": [88824, 59488, 33427]}                     # ms, 1-3 ranks
for name, data, ref, xlab, ylim in (("fig_cpu_scaling", cpu_data, "32 threads", "MPI ranks (one per node)", (25, 95)),):
    fig, ax = plt.subplots(figsize=(FULL, HALF_H))   # full column width, same height as fig_nsys beside it
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.215, top=0.965)
    for (lab, t), c, m in zip(data.items(), [BLUE, GREEN, AMBER], ["o", "s", "^"]):
        ax.plot([1, 2, 3], [v / 1e3 for v in t], "-" + m, color=c, label=lab)
    t1 = data[ref][0] / 1e3
    ax.plot([1, 2, 3], [t1, t1 / 2, t1 / 3], "--", color=GRAY, lw=1.0, label="ideal")
    ax.set_xticks([1, 2, 3])
    ax.set_xlim(0.85, 3.15)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlab)
    ax.set_ylabel("time (s)")
    ax.legend(loc="upper right", labelspacing=0.2, handlelength=1.8)
    save(fig, name)


# ── Polaris (one node, 4x A100), K = 5, J = 1, n_T = 4 ───────────────────────────────
# CUDA-Q MQPU: exact wall times from Polaris_HiPC/logs/kqd_results_4gpu.txt (logged as "s",
# actually ms). Emulator times: from the output files of the Polaris runs, as plotted in the
# submitted paper (values transcribed from those plots, about 5% read-off precision). The
# optimised emulator is the CUDA-Q time divided by the plotted speedup.
NQP = list(range(10, 29))
cudaq_mqpu = dict(zip(range(10, 31), [33.69, 35.82, 40.35, 43.81, 45.31, 46.88, 58.36, 69.62, 77.60,
                                      104.07, 287.03, 654.24, 1298.62, 2629.69, 5416.29, 11190.29,
                                      23204.52, 48124.52, 99917.90, 207002.44, 431540.69]))
speedup_opt = dict(zip(NQP, [5.52, 5.35, 5.60, 5.69, 5.40, 4.64, 4.42, 4.22, 3.66, 3.30, 4.45, 4.85,
                             4.86, 4.87, 4.86, 4.86, 4.87, 4.87, 4.80]))
opt_4gpu = {n: cudaq_mqpu[n] / speedup_opt[n] for n in NQP}
orig_gpu = {   # original emulator, C = 1, wall time in ms on 1-4 GPUs
    1: [26.8, 28.1, 31.1, 34.1, 36.5, 163, 250, 259, 292, 347, 508, 830, 1661, 4626, 10760, 23780,
        50510, 109500, 232500],
    2: [13.8, 14.9, 16.2, 17.5, 19.0, 112, 158, 180, 200, 228, 300, 445, 774, 1855, 5013, 11660,
        25510, 55290, 125000],
    3: [14.5, 15.4, 16.7, 18.1, 19.6, 120, 180, 190, 210, 235, 340, 464, 774, 1855, 5013, 11660,
        25510, 55290, 121000],
    4: [7.6, 8.5, 9.2, 10.0, 10.6, 99, 198, 171, 181, 200, 224, 288, 409, 725, 2082, 5515, 12690,
        27510, 62800],
}
orig_4gpu = dict(zip(NQP, orig_gpu[4]))
# coarsening factor C = 2 and 4 on four GPUs, as ratios to C = 1 read from the coarsening plot
r_c2 = [1.12, 1.13, 1.18, 1.19, 1.19, 1.0, 0.80, 1.0, 1.0, 1.0, 1.04, 1.09, 1.16, 1.16, 1.0, 1.0,
        1.0, 1.0, 1.0]
r_c4 = [1.37, 1.38, 1.52, 1.54, 1.54, 1.03, 0.81, 1.01, 1.02, 1.04, 1.21, 1.31, 1.50, 1.48, 1.18,
        1.18, 1.18, 1.17, 1.19]
WIDE = (FULL, 2.0)

fig, ax = full_fig()
ax.semilogy(list(cudaq_mqpu), [v / 1e3 for v in cudaq_mqpu.values()], "-D", color=PINK, ms=3,
            label="CUDA-Q MQPU")
ax.semilogy(NQP, [orig_4gpu[n] / 1e3 for n in NQP], "-^", color=GREEN, label="original emulator")
ax.semilogy(NQP, [opt_4gpu[n] / 1e3 for n in NQP], "-.v", color=DKGREEN, label="optimised emulator")
ax.annotate("%.1f×" % (cudaq_mqpu[28] / opt_4gpu[28]), (28, opt_4gpu[28] / 1e3), xytext=(6, -6),
            textcoords="offset points", fontsize=6.5, fontweight="bold")
ax.set_xticks(list(range(10, 31, 2)))
ax.set_xlabel("$n_Q$")
ax.set_ylabel("wall time")
time_axis(ax)
ax.set_ylim(0.004, 900)
ax.legend(loc="upper left", labelspacing=0.2, handlelength=2.0)
save(fig, "fig_polaris_comparison")

fig, ax = half_fig()
for g, c, m in zip((1, 2, 3, 4), [RED, AMBER, BLUE, GREEN], ["o", "s", "^", "D"]):
    ax.semilogy(NQP, [v / 1e3 for v in orig_gpu[g]], "-" + m, color=c, ms=2.6,
                label="%d GPU%s" % (g, "" if g == 1 else "s"))
ax.set_xticks(list(range(10, 29, 4)))
ax.set_xlabel("$n_Q$")
ax.set_ylabel("wall time")
time_axis(ax)
ax.set_ylim(0.004, 2000)
ax.legend(loc="upper left", labelspacing=0.15, handlelength=1.8)
save(fig, "fig_polaris_strong_scaling")

fig, ax = half_fig()
ax.plot(NQP, [speedup_opt[n] for n in NQP], "-o", color=DKGREEN, ms=3, mfc="white")
for n, dy in ((13, 5), (19, -10)):
    ax.annotate("%.1f×" % speedup_opt[n], (n, speedup_opt[n]), xytext=(0, dy), textcoords="offset points",
                ha="center", fontsize=6.5)
ax.set_ylim(0, 6.5)
ax.set_xticks(list(range(10, 29, 4)))
ax.set_xlabel("$n_Q$")
ax.set_ylabel("speedup over CUDA-Q")
save(fig, "speedup")

fig, ax = half_fig()
c1 = [orig_4gpu[n] for n in NQP]
for lab, vals, c, m in (("$C=1$", c1, BLUE, "o"), ("$C=2$", [v * r for v, r in zip(c1, r_c2)], GREEN, "s"),
                        ("$C=4$", [v * r for v, r in zip(c1, r_c4)], AMBER, "^")):   # colours as fig_gpu_scaling
    ax.semilogy(NQP, [v / 1e3 for v in vals], "-" + m, color=c, ms=2.6, label=lab)
ax.set_xticks(list(range(10, 29, 4)))
ax.set_xlabel("$n_Q$")
ax.set_ylabel("wall time")
time_axis(ax)
ax.set_ylim(0.004, 900)
ax.legend(loc="upper left", labelspacing=0.15, handlelength=1.8)
save(fig, "fig_polaris_coarsening")

# per-kernel GPU time per rank at nQ = 16 on the A5000 cluster (Nsight Systems, original emulator)
kernels = ["reduce", "X", "RXX", "RYY", "RZZ", "H", "CX", "insert", "extract", "Sdg", "Y", "Z"]
ktime = {"rank 0 ($k=3$)": [1.135, 0.968, 0.805, 0.803, 0.783, 0.536, 0.377, 0.346, 0.315, 0.183, 0.180, 0.166],
         "rank 1 ($k=1$)": [1.142, 0.972, 0.812, 0.810, 0.789, 0.548, 0.386, 0.363, 0.324, 0.188, 0.184, 0.168],
         "rank 2 ($k=2$)": [1.130, 0.940, 0.803, 0.800, 0.780, 0.532, 0.381, 0.354, 0.317, 0.183, 0.179, 0.165]}
# same height and top margin as the half-width figures, so it lines up with Figs. 6 and 7
fig, ax = plt.subplots(figsize=(FULL, HALF_H))
fig.subplots_adjust(left=0.115, right=0.985, bottom=0.215, top=0.965)
xb = np.arange(len(kernels))
for i, ((lab, vals), c) in enumerate(zip(ktime.items(), [BLUE, RED, GREEN])):
    ax.bar(xb + (i - 1) * 0.27, vals, 0.25, color=c, label=lab)
ax.set_xticks(xb)
ax.set_xticklabels(kernels, rotation=30, ha="right", rotation_mode="anchor")
ax.set_xlim(-0.6, len(kernels) - 0.4)
ax.set_ylabel("GPU time (ms)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=3, columnspacing=1.0, handlelength=1.2)
ax.set_ylim(0, 1.4)
save(fig, "fig_nsys")
