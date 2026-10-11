"""Toeplitz first-row reconstruction against the full projected matrices (Reviewer 1, Q2).

In the single-excitation sector, with the same Trotter circuit as the emulator (n_T steps of size
k*dt/n_T for Krylov index k), build
  full:      S_jk = <psi_j|psi_k>,  H_jk = <psi_j|H|psi_k>,  psi_k = U_k psi_0
  Toeplitz:  S_jk = S(k-j), H_jk = H(k-j) from the first row (what the emulator does)
and compare the lowest generalised eigenvalue (1e-8 shift, 1e-3 threshold) and the matrices.
Also prints the smallest overlap eigenvalue at K = 5 for the Polaris settings (J = 1, n_T = 4).

Usage:  python full_matrix_check.py
"""
import numpy as np
import exact_propagator_ref as ref


def lowest(h, s):
    return ref.lowest_gevp(h, s + 1e-8 * np.eye(len(s)))


def states(nq, j, nt, kmax):
    hs = ref.sector_hamiltonian(nq, j, j, j)
    lam = np.linalg.eigvalsh(hs)
    dt = np.pi / max(abs(lam[0]), abs(lam[-1]))
    psi0 = np.zeros(nq, dtype=complex)
    psi0[nq // 2 + 1] = 1.0
    psis = [ref.trotter_propagator(nq, k * dt, nt, j, j, j) @ psi0 for k in range(kmax)]
    return hs, lam[0], psis


def toeplitz(row, k):
    return np.array([[row[q - p] if q >= p else np.conj(row[p - q]) for q in range(k)] for p in range(k)])


print("nQ nT  K | E0 full     E0 Toeplitz  |diff|    max|H_full - H_toep|  max|S_full - S_toep|")
for nq in (10, 16, 20):
    for nt in (1, 2, 4, 8, 16, 32):
        hs, e0, psis = states(nq, 0.5, nt, 4)
        for K in (2, 4):
            P = np.array(psis[:K]).T
            sf, hf = P.conj().T @ P, P.conj().T @ hs @ P
            fs = [np.vdot(psis[0], p) for p in psis[:K]]
            fh = [np.vdot(psis[0], hs @ p) for p in psis[:K]]
            st, ht = toeplitz(fs, K), toeplitz(fh, K)
            a, b = lowest(hf, sf), lowest(ht, st)
            print("%2d %2d %2d | %.6f   %.6f    %.1e   %.1e              %.1e"
                  % (nq, nt, K, a, b, abs(a - b), np.abs(hf - ht).max(), np.abs(sf - st).max()))

print("\nPolaris settings (J = 1, n_T = 4, K = 5): smallest eigenvalue of the Toeplitz overlap matrix")
for nq in range(9, 31):
    hs, e0, psis = states(nq, 1.0, 4, 5)
    fs = [np.vdot(psis[0], p) for p in psis]
    print("nQ=%2d  min eig S = %.1e" % (nq, np.linalg.eigvalsh(toeplitz(fs, 5))[0]))
