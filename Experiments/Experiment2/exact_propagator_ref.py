"""Reference values for Experiment 2 (Trotterisation error at fixed Krylov dimension).

The Heisenberg chain conserves the number of flipped spins, and the reference state
has one flipped spin, so every state in the KQD workflow stays in the nQ-dimensional
single-excitation sector. In that sector this script computes, for each nQ:

  E0_exact    the exact ground-state energy of the sector (the emulator prints the same),
  E0_prop(K)  KQD with the exact propagator e^{-iH k dt}, the n_T -> infinity limit,
  E0_trot(K)  KQD with the same Trotter circuit as the emulator (bond exponentials,
              even then odd bonds, every other step reversed), one value per n_T.

dt, the flipped site, the Toeplitz fill from the first row, the 1e-8 Tikhonov shift
and the 1e-3 overlap threshold are those of ../Experiment1/linebyline.cu, so

  E0_trot(K) - E0_prop(K)   is the Trotter error at this K,
  E0_prop(K) - E0_exact     is the Krylov (subspace) error at this K.

E0_trot is an independent check of the GPU runs: if e2_trotter_sweep.csv from run.sh
is in this folder, the script compares it with E0_trot entry by entry.

Usage:  python exact_propagator_ref.py            (nQ 10 16 20, n_T 1..32, K = 4)
        python exact_propagator_ref.py --nq 10 12 --nt 1 2 4 --k 4 --j 0.5
Writes e2_reference.csv and, if matplotlib is available, fig_trotter_error.png.
"""
import argparse, csv, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sector_hamiltonian(nq, jx, jy, jz):
    """H restricted to one flipped spin, as H_proj in linebyline.cu."""
    h = np.zeros((nq, nq))
    for i in range(nq):
        touching = (1 if i > 0 else 0) + (1 if i < nq - 1 else 0)
        h[i, i] = (nq - 1 - touching) * jz - touching * jz
        if i < nq - 1:
            h[i, i + 1] = h[i + 1, i] = jx + jy
    return h


def bond_exponential(nq, a, tau, jx, jy, jz):
    """exp(-i tau (JX XX + JY YY + JZ ZZ)) on bond (a, a+1), in the sector.

    With the flipped spin on a or a+1 the bond acts as [[-JZ, JX+JY], [JX+JY, -JZ]];
    with it elsewhere ZZ = +1, a phase e^{-i tau JZ}."""
    u = np.eye(nq, dtype=complex) * np.exp(-1j * tau * jz)
    blk = np.array([[-jz, jx + jy], [jx + jy, -jz]], dtype=float)
    w, v = np.linalg.eigh(blk)
    u[a:a + 2, a:a + 2] = (v * np.exp(-1j * tau * w)) @ v.conj().T
    return u


def trotter_propagator(nq, t, n_steps, jx, jy, jz):
    """The emulator's Trotter circuit: even bonds then odd bonds on even steps,
    the reverse order on odd steps. Bonds within a group are disjoint and commute."""
    tau = t / n_steps
    even = np.eye(nq, dtype=complex)
    odd = np.eye(nq, dtype=complex)
    for a in range(0, nq - 1, 2):
        even = bond_exponential(nq, a, tau, jx, jy, jz) @ even
    for a in range(1, nq - 1, 2):
        odd = bond_exponential(nq, a, tau, jx, jy, jz) @ odd
    u = np.eye(nq, dtype=complex)
    for s in range(n_steps):
        u = (odd @ even @ u) if s % 2 == 0 else (even @ odd @ u)
    return u


def lowest_gevp(h, s, threshold=1e-3):
    """solve_gen_eig of linebyline.cu: drop overlap directions at or below the
    threshold, then the lowest eigenvalue of S^{-1/2} H S^{-1/2} in the rest."""
    if h.shape[0] == 1:
        return float(h[0, 0].real)
    sv, svec = np.linalg.eigh(s)
    keep = sv > threshold
    if not keep.any():
        return float("nan")
    p = svec[:, keep]
    hr, sr = p.conj().T @ h @ p, p.conj().T @ s @ p
    w, v = np.linalg.eigh(sr)
    sinv = (v / np.sqrt(np.maximum(w, 1e-20))) @ v.conj().T
    return float(np.linalg.eigvalsh(sinv @ hr @ sinv)[0])


def kqd_energies(first_s, first_h, kmax):
    """E0(K) for K = 1..kmax from the first row, as in linebyline.cu."""
    out = []
    for k in range(1, kmax + 1):
        s = np.zeros((k, k), dtype=complex)
        h = np.zeros((k, k), dtype=complex)
        for i in range(k):
            for j in range(k):
                d = abs(i - j)
                s[i, j] = first_s[d] if i <= j else np.conj(first_s[d])
                h[i, j] = first_h[d] if i <= j else np.conj(first_h[d])
            s[i, i] += 1e-8
        out.append(lowest_gevp(h, s))
    return out


def first_row(hs, e, dt, kmax, propagator):
    psi0 = np.zeros(hs.shape[0], dtype=complex)
    psi0[e] = 1.0
    fs, fh = [], []
    for k in range(kmax):
        psi = propagator(k * dt) @ psi0
        fs.append(np.vdot(psi0, psi))
        fh.append(np.vdot(psi0, hs @ psi))
    return fs, fh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nq", type=int, nargs="+", default=[10, 16, 20])
    ap.add_argument("--nt", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--j", type=float, default=0.5)
    a = ap.parse_args()
    jx = jy = jz = a.j

    gpu = {}
    gpu_csv = os.path.join(HERE, "e2_trotter_sweep.csv")
    if os.path.exists(gpu_csv):
        for r in csv.DictReader(open(gpu_csv)):
            try:
                gpu[(int(r["nQ"]), int(r["nT"]))] = [float(r["E0_K%d" % k]) for k in range(1, a.k + 1)]
            except (KeyError, ValueError):
                pass

    def gpu_first_row(nq, nt):
        """S(k), H(k) printed by the emulator in logs/qkd_results_nQ*_nT*.txt."""
        path = os.path.join(HERE, "logs", "qkd_results_nQ%d_nT%d.txt" % (nq, nt))
        if not os.path.exists(path):
            return None
        fs, fh = {}, {}
        for line in open(path):
            mm = re.match(r"\s*k=(\d+)\s+S=\(([^,]+),\s*([^)]+)\)\s+H=\(([^,]+),\s*([^)]+)\)", line)
            if mm:
                k = int(mm.group(1))
                fs[k] = complex(float(mm.group(2)), float(mm.group(3)))
                fh[k] = complex(float(mm.group(4)), float(mm.group(5)))
        return fs, fh

    rows, worst, worst_elem = [], 0.0, 0.0
    for nq in a.nq:
        hs = sector_hamiltonian(nq, jx, jy, jz)
        lam = np.linalg.eigvalsh(hs)
        e0_exact = float(lam[0])
        dt = np.pi / max(abs(lam[0]), abs(lam[-1]))
        e = nq // 2 + 1                                   # flipped site, as excBit in the code
        w, v = np.linalg.eigh(hs)
        exact_u = lambda t: (v * np.exp(-1j * t * w)) @ v.conj().T
        e_prop = kqd_energies(*first_row(hs, e, dt, a.k, exact_u), a.k)
        print("\nnQ=%d  dt=%.6f  E0_exact=%.10f  E0_prop(K=1..%d)=%s"
              % (nq, dt, e0_exact, a.k, ", ".join("%.10f" % x for x in e_prop)))
        for nt in a.nt:
            trot_u = lambda t, nt=nt: trotter_propagator(nq, t, nt, jx, jy, jz)
            fs_t, fh_t = first_row(hs, e, dt, a.k, trot_u)
            e_trot = kqd_energies(fs_t, fh_t, a.k)
            fr = gpu_first_row(nq, nt)
            if fr:
                d = max(max(abs(fr[0][k] - fs_t[k]), abs(fr[1][k] - fh_t[k])) for k in fr[0] if k < a.k)
                worst_elem = max(worst_elem, d)
                # smallest overlap eigenvalue at K = a.k: near zero means the Krylov
                # vectors are linearly dependent and E0(K) is not meaningful there
                s = np.array([[fs_t[abs(i - j)] if i <= j else np.conj(fs_t[abs(i - j)])
                               for j in range(a.k)] for i in range(a.k)])
                print("  n_T=%-3d |GPU first row - sector Trotter| = %.1e,  min eig S(K=%d) = %.1e"
                      % (nt, d, a.k, np.linalg.eigvalsh(s)[0]))
            g = gpu.get((nq, nt))
            diff = max(abs(x - y) for x, y in zip(e_trot, g)) if g else float("nan")
            if g:
                worst = max(worst, diff)
            print("  n_T=%-3d E0_trot(K=%d)=%.10f  Trotter error=%+.3e  Krylov error=%+.3e%s"
                  % (nt, a.k, e_trot[-1], e_trot[-1] - e_prop[-1], e_prop[-1] - e0_exact,
                     "" if not g else "   |GPU - this| max over K = %.1e" % diff))
            rows.append([nq, nt, a.j, e0_exact] + e_prop + e_trot
                        + (g if g else [""] * a.k)
                        + [e_trot[-1] - e_prop[-1], e_prop[-1] - e0_exact])

    head = (["nQ", "nT", "J", "E0_exact"] + ["E0_prop_K%d" % k for k in range(1, a.k + 1)]
            + ["E0_trot_K%d" % k for k in range(1, a.k + 1)] + ["E0_gpu_K%d" % k for k in range(1, a.k + 1)]
            + ["trotter_error_K%d" % a.k, "krylov_error_K%d" % a.k])
    with open(os.path.join(HERE, "e2_reference.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(head)
        wr.writerows(rows)
    print("\nwrote e2_reference.csv")
    if gpu:
        print("largest |GPU E0 - sector Trotter E0| over all rows: %.2e" % worst)
    if worst_elem:
        print("largest |GPU S(k),H(k) - sector Trotter| over all rows: %.2e" % worst_elem)
        print("(E0 differences at K >= 3 with identical matrix elements come from the C++ Jacobi\n"
              " GEVP solve or from a singular overlap matrix; the energies here use numpy.)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found, no figure")
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for nq in a.nq:
        pts = [(r[1], abs(r[-2])) for r in rows if r[0] == nq]
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, label="$n_Q=%d$" % nq)
    ax.set_xlabel("Trotter steps $n_T$")
    ax.set_ylabel("$|E_0^{\\mathrm{Trot}}(K) - E_0^{\\mathrm{exact\\,prop}}(K)|$")
    ax.set_title("Trotter error at $K=%d$, $J=%g$" % (a.k, a.j), fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_trotter_error.png"), dpi=300)
    print("wrote fig_trotter_error.png")


if __name__ == "__main__":
    main()
