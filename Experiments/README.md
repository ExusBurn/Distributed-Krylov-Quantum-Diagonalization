# Camera-ready experiments (HiPC 2026)

Two experiments promised in the rebuttal, both on the RTX A5000 teaching cluster
with one GPU. Submit each script from its own folder (`sbatch run.sh`); every script
builds its binary, writes a CSV next to itself and keeps per-run logs in a `logs*`
folder.

## Experiment 1: equal resources (Reviewer 1)

The emulator against CUDA-Q on the same single GPU, nQ = 10..26, J = 0.5, K = 4,
n_T = 4, three repeats per size (edit `Experiment1/params.txt` to change).

| script | code | output |
|---|---|---|
| `Experiment1/run.sh` | `linebyline.cu` (A5000 emulator, any rank count) | `e1_emulator_1gpu.csv` |
| `Experiment1/run_cudaq.sh` | `cudaq_1gpu.cpp` (CUDA-Q, nvidia target, fp64) | `e1_cudaq_nofuse_1gpu.csv`, `e1_cudaq_fused_1gpu.csv` |
| `Experiment1/run_optimised.sh` (optional) | `../Polaris_HiPC/linebyline_polaris.cu`, built for sm_86 | `e1_optimised_1gpu.csv` |

Both codes time the same region, the loop over Krylov indices k = 1..K-1, and print
`TOTAL ... ms=` (the optimised code prints `Wall time: ... ms` for the same region).
`cudaq_1gpu.cpp` is `CUDAQ/CUDAQ.cpp` with the k = 0 elements computed analytically,
as in the emulator and the MQPU baseline, the compute-only timer, optional K and n_T
on the input line, and the emulator's GEVP settings (1e-8 shift, 1e-3 threshold),
so all backends report energies from the same classical solve. No profiler is
attached during timing.

Afterwards, on the laptop: `python Experiment1/plot_e1.py` (medians, speed-ups,
energy agreement, `fig_e1_1gpu.png`).

### Three nodes, one GPU each (Fig. 5 of the camera-ready paper)

`Experiment1/run_cudaq_mpi.sh` asks for three nodes with one RTX A5000 each and runs
nQ = 18..26, three repeats, with the three codes interleaved for every (nQ, repeat):
the original emulator on 3 MPI ranks, and CUDA-Q with gate fusion off and on.
`cudaq_mpi.cpp` is `cudaq_1gpu.cpp` with the Krylov indices k = 1..K-1 assigned
round-robin to MPI ranks, one `MPI_Allreduce` of the 4K matrix-element doubles at the
end, and the timer between two barriers, so CUDA-Q is distributed the same way as the
emulator. Outputs: `e1_emulator_mpi3.csv`, `e1_cudaq_mpi3_nofuse.csv`,
`e1_cudaq_mpi3_fused.csv` (job 28037). `Experiment1/e1_mpi3_results.txt` lists the raw
times, medians, speed-ups and the 1 -> 3 GPU scaling. The emulator energies in
`e1_emulator_mpi3.csv` come from the cluster copy of `linebyline.cu`, which still had the
old Jacobi rotation in the GEVP solve; the timed loop does not include the solve, and the
CUDA-Q energies of the same run match the reference.

## Experiment 2: Trotter error at fixed Krylov dimension (Reviewer 2)

`Experiment2/run.sh` runs the same emulator source at K = 4, J = 0.5 for
nQ in {10, 16, 20} and n_T in {1, 2, 4, 8, 16, 32} (edit `Experiment2/params.txt`),
and writes `e2_trotter_sweep.csv` with E0 at every K.

Afterwards, on the laptop: `python Experiment2/exact_propagator_ref.py`. In the
single-excitation sector it computes the exact ground-state energy, the KQD estimate
with the exact propagator (the n_T -> infinity limit) and the same Trotter circuit
as the emulator, then reports the Trotter error and the Krylov error separately,
checks the GPU values against the sector Trotter values, and draws
`fig_trotter_error.png`. The sector Trotter reproduces the paper's Polaris
convergence values (nQ = 10, J = 1, K = 5: 5.00, 2.37, 1.70, 1.42, 1.39).

## Figures in the paper

`python plot_paper_figs.py` (from this folder) draws Figs. 2-7 of the camera-ready paper
into `figures/` from the CSVs and logs above (energies are recomputed from the logged
first-row matrix elements with the current solver). Fig. 4 is the one-GPU run and Fig. 5
the three-node run above. The strong-scaling times of the original A5000 runs are listed
in the script; the OpenMP static and dynamic sweep is quoted in the text only.
`Experiment2/full_matrix_check.py` compares the first-row (Toeplitz) reconstruction with
the full projected matrices and prints the smallest overlap eigenvalues for the Polaris
settings.

## CUDA-Q settings

`run_cudaq.sh` builds with `nvq++ --target nvidia --target-option fp64` (CUDA-Q 0.16.0)
and checks that the fp64 back end is linked. `FUSION=off` sets
`CUDAQ_FUSION_MAX_QUBITS=0` and `CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS=0`, so CUDA-Q
applies every gate separately (`e1_cudaq_nofuse_1gpu.csv`); the default run keeps gate
fusion on (`e1_cudaq_fused_1gpu.csv`).

Run order on the cluster (each from its own folder):
`Experiment1/run.sh`, `Experiment1/run_cudaq.sh` (with and without `FUSION=off`),
`Experiment1/run_optimised.sh`, `Experiment2/run.sh`.
Cluster user names in the logs are replaced by `user`.

## Input format

Both codes read `input.txt` lines of the form `JX JY JZ nQ [K] [n_T]`; the defaults
K = 4 and n_T = 4 reproduce the original runs. The scripts write this file.
