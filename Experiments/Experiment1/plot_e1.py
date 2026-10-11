"""Collate and plot Experiment 1 (one RTX A5000, emulator against CUDA-Q).

Reads the CSVs written by run.sh, run_cudaq.sh and (optionally) run_optimised.sh,
takes the median over repeats for each nQ, prints a table with the speed-ups and
the energy agreement, writes e1_summary.csv, and draws fig_e1_1gpu.png.

Usage (on the laptop, after copying the CSVs into this folder):
    python plot_e1.py
"""
import csv, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"emulator": "e1_emulator_1gpu.csv", "cudaq": "e1_cudaq_nofuse_1gpu.csv",
         "cudaq_fused": "e1_cudaq_fused_1gpu.csv", "optimised": "e1_optimised_1gpu.csv"}


def load(name):
    path = os.path.join(HERE, FILES[name])
    if not os.path.exists(path):
        return {}
    by = {}
    for r in csv.DictReader(open(path)):
        try:
            nq, ms = int(r["nQ"]), float(r["compute_ms"])
        except (KeyError, ValueError):
            continue
        try:
            e0 = float(r["E0_kqd"])
        except (KeyError, ValueError):
            e0 = float("nan")      # the optimised code does not always print E0 on a parsable line
        by.setdefault(nq, []).append((ms, e0))
    return {nq: (statistics.median([t for t, _ in v]), min(t for t, _ in v), max(t for t, _ in v),
                 v[0][1], len(v)) for nq, v in by.items()}


def main():
    d = {k: load(k) for k in FILES}
    if not d["emulator"] or not d["cudaq"]:
        print("need e1_emulator_1gpu.csv and e1_cudaq_nofuse_1gpu.csv in", HERE)
        return
    nqs = sorted(set(d["emulator"]) | set(d["cudaq"]))
    rows = []
    print("%4s %12s %12s %12s %9s %9s %12s" % ("nQ", "emulator ms", "CUDA-Q ms", "optimised ms",
                                               "speed-up", "opt s-up", "|dE0| emu-CQ"))
    for nq in nqs:
        e, c, o = d["emulator"].get(nq), d["cudaq"].get(nq), d["optimised"].get(nq)
        su = c[0] / e[0] if e and c else float("nan")
        so = c[0] / o[0] if o and c else float("nan")
        de = abs(e[3] - c[3]) if e and c else float("nan")
        print("%4d %12s %12s %12s %9.2f %9.2f %12.2e" % (
            nq, "%.1f" % e[0] if e else "-", "%.1f" % c[0] if c else "-",
            "%.1f" % o[0] if o else "-", su, so, de))
        rows.append([nq, e[0] if e else "", c[0] if c else "", o[0] if o else "", su, so, de])
    with open(os.path.join(HERE, "e1_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["nQ", "emulator_ms_median", "cudaq_ms_median", "optimised_ms_median",
                    "speedup_emulator", "speedup_optimised", "abs_dE0_emulator_cudaq"])
        w.writerows(rows)
    print("wrote e1_summary.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found, no figure")
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, lab, sty in (("cudaq", "CUDA-Q, fusion off", "s--"), ("cudaq_fused", "CUDA-Q, fusion on", "x:"),
                          ("emulator", "emulator", "o-"), ("optimised", "optimised emulator", "^-")):
        if not d[key]:
            continue
        xs = sorted(d[key])
        ax.semilogy(xs, [d[key][x][0] / 1000 for x in xs], sty, ms=3, label=lab)
    ax.set_xlabel("$n_Q$")
    ax.set_ylabel("compute time (s)")
    ax.set_title("One RTX A5000, fp64, $K=4$, $n_T=4$", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_e1_1gpu.png"), dpi=300)
    print("wrote fig_e1_1gpu.png")


if __name__ == "__main__":
    main()
