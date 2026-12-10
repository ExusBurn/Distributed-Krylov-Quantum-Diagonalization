# Polaris codes (HiPC 2026, Section VI)

Codes used for the single-node Polaris experiments (ALCF, 4x NVIDIA A100 40 GB per node).
Model: 1D Heisenberg XXX chain, J_X = J_Y = J_Z = 1, single-excitation reference state,
K = 5, n_T = 4, dt = pi / ||H|| of the single-excitation sector.

| file | what it is |
|---|---|
| `linebyline_polaris.cu` | Optimised CUDA+MPI emulator: one Trotter evolution per Krylov index, buffers allocated outside the bond/Pauli loop, persistent reduction scalar, compile-time thread coarsening (`-DCOARSEN=1/2/4`). |
| `cudaQ_mqpu.cpp` | CUDA-Q baseline on the MQPU platform. Per Krylov index it issues four `observe_async` calls (Re/Im of S(k) and H(k)), one per GPU. |
| `logs/` | Record of the CUDA-Q MQPU run used in the paper (see below). |

## Building and running

Optimised emulator (one MPI rank per GPU):

```bash
# adjust the MPI include and library flags to your system
nvcc -O3 -std=c++17 -arch=sm_80 -DCOARSEN=1 linebyline_polaris.cu -o kqd_polaris -lmpi
echo "1.0 1.0 1.0 20 5" > input.txt              # JX JY JZ nQ K [n_T]
mpiexec -n 4 --ppn 4 ./kqd_polaris
```

CUDA-Q baseline (CUDA-Q 0.14.2 was used for the paper):

```bash
nvq++ cudaQ_mqpu.cpp -o kqd_4gpu --target nvidia --target-option mqpu,fp64
echo "1.0 1.0 1.0 20" > input.txt                 # one test case per line: JX JY JZ nQ
./kqd_4gpu                                        # writes kqd_results.txt
```

`logs/run_cudaq.sh` is the PBS script of the run in the paper (the project, the work directory
and the e-mail line are replaced by placeholders; set them for your allocation).

## logs/

* `kqd_results_4gpu.txt`: CUDA-Q MQPU results for nQ = 9..30, with the first-row matrix
  elements S(k), H(k) for every size. The `wall time ... s` values in this file are
  **milliseconds** (the print label is wrong): nQ = 28 took 99917.90 ms = 99.9 s.
* `kqd_results_Observe_FINAL.txt`, `kqd_cudaq_2.out`, `input.txt`: the other output of that run.
* `cudaQ_mgpu.cpp`: the exact source that was compiled for that run (same as
  `cudaQ_mqpu.cpp` apart from comments and the eigensolver fix below).

## Note on the energies

The classical post-processing (`jacobi_eigh` and `solve_gen_eig`) was updated after these
runs, so the energies printed in `logs/` can differ at K >= 3 from those in the paper. The
paper's energies are computed from the logged matrix elements with the current solve
(1e-8 diagonal shift, overlap eigenvalues at or below 1e-3 dropped). Matrix elements and
timings are unaffected, because the solve is outside the timed region.

`as_run/` holds the exact `linebyline_polaris.cu` and `cudaQ_mqpu.cpp` that produced the paper's
Polaris numbers, before the eigensolver fix. They differ from the files above in the five lines
of the complex Jacobi rotation in `jacobi_eigh`. In addition, `linebyline_polaris.cu` now reads an optional
n_T from `input.txt` (`JX JY JZ nQ K [n_T]`, 4 by default) and accepts K up to 64 and any number of GPUs, for
the runs of `Run/`; with the paper's inputs it behaves as before.
