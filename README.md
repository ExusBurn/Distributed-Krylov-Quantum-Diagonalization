# Evolve Once, Measure Many

A distributed multi-GPU statevector emulator for **Krylov quantum diagonalisation (KQD)**, written in CUDA and MPI.
This is the code of the paper

> A. Iyer, N. Shah and P. Motamarri, "Evolve Once, Measure Many: Accelerating Statevector Simulation of Krylov
> Quantum Diagonalisation on Distributed Multi-GPU Systems", *IEEE International Conference on High Performance
> Computing, Data, and Analytics (HiPC 2026)*.

KQD estimates the ground-state energy of a many-body Hamiltonian. It evolves a reference state |ψ0⟩ with
U = e^{−iH dt}, measures the first-row matrix elements S(k) = ⟨ψ0|U^k|ψ0⟩ and H(k) = ⟨ψ0|H U^k|ψ0⟩ with the efficient
Hadamard test, and solves the small generalised eigenvalue problem H̃c = λS̃c classically. Quantum hardware is noisy and
scarce, so KQD is checked and tuned on exact statevector simulators first. Circuit-level simulators such as CUDA-Q run
the expensive Trotter evolution again for every matrix element, four times for every Krylov index k.

## Key ideas

1. **Evolve once, measure many.** For a fixed k, every measurement uses the same evolved state U^k|ψ0⟩. The emulator
   owns the statevector, so it evolves once and gives each measurement a device-to-device copy. The matrix elements are
   still ancilla expectation values, as on hardware.
2. **One Krylov index per GPU.** The Krylov indices are independent. Each MPI rank (one GPU) takes its own indices, and
   the only communication is one reduction of four doubles per k to rank 0. No statevector moves between GPUs or nodes.
3. **qHiPSTER-style kernels on GPUs.** Each gate updates disjoint amplitude pairs (or quartets), one group per thread,
   following the index arithmetic of Intel's qHiPSTER CPU simulator. Each two-qubit rotation R_XX, R_YY, R_ZZ is one
   4×4 kernel, so a Trotter bond costs 3 sweeps of the statevector instead of 21 gates in the CUDA-Q circuit. The
   evolution runs only on the half of the array where the ancilla is |1⟩.

Three systems-level optimisations (one Trotter evolution per k instead of two, buffers allocated once instead of about
900 `cudaMalloc`/`cudaFree` pairs, one persistent reduction scalar) give 3.0× at 28 qubits on Polaris and 1.35× at
26 qubits on one RTX A5000.

## Main results

1D Heisenberg chain, double precision. The emulator gives the same energies as CUDA-Q at every size.

| Platform | Comparison | Result |
|---|---|---|
| One RTX A5000 | optimised emulator vs CUDA-Q, gate fusion off | **4.1×** at 26 qubits (30.5 s vs 126.0 s) |
| Three nodes, one RTX A5000 each, 1 Gb/s Ethernet | original emulator vs CUDA-Q, both over MPI, gate fusion off | **3.2×** at 26 qubits (13.4 s vs 42.7 s) |
| One Polaris node, 4 × A100 (ALCF) | optimised emulator vs CUDA-Q MQPU, default settings | **3.3–5.7×** for 10–28 qubits; 28 qubits in 20.8 s vs 99.9 s |

Limitations: the copies cost memory, so the emulator reaches 28+1 qubits on a 40 GB A100, where CUDA-Q reaches 30. With
gate fusion on, CUDA-Q is faster than the emulator at large sizes on the A5000.

## Repository layout

| Folder | Contents |
|---|---|
| `Polaris_HiPC/` | The optimised emulator (`linebyline_polaris.cu`) and the CUDA-Q MQPU baseline (`cudaQ_mqpu.cpp`) of the Polaris experiments; `as_run/` holds the exact sources that produced the paper's Polaris numbers; `logs/` the CUDA-Q run. See its README. |
| `Experiments/` | The camera-ready experiments on the RTX A5000 cluster (Experiment 1: one GPU and three nodes; Experiment 2: Trotter error; Experiment 3: `cudaMalloc` latency and strong scaling), and the scripts that draw the paper's figures. See its README. |
| `ParallelEmulation/` | The original CUDA+MPI emulator (`linebyline.cu`) and its profiling version. |
| `ParallelEmulationCPU/` | The OpenMP+MPI CPU port (`kqd_openmp.cpp`). |
| `CUDAQ/` | The first CUDA-Q baseline (`CUDAQ.cpp`). |
| `Output_Plots/` | Plotting scripts and Nsight Systems kernel summaries of the original runs. |
| `Extensions/` | Earlier variants of the emulator and a classical KQD reference, not used for the paper. |

## Building and running

Requirements: CUDA 11.8 or later, an MPI library, and CUDA-Q for the baselines (0.16.0 on the A5000 cluster, 0.14.2 on Polaris).
Python 3 with NumPy, SciPy and Matplotlib draws the figures.

Optimised emulator, one MPI rank per GPU (use `-arch=sm_80` for the A100, `-arch=sm_86` for the RTX A5000):

```bash
cd Polaris_HiPC
nvcc -O3 -std=c++17 -arch=sm_80 -DCOARSEN=1 linebyline_polaris.cu -o kqd_polaris -lmpi   # add your MPI flags
echo "1.0 1.0 1.0 20 5" > input.txt          # JX JY JZ nQ K
mpiexec -n 4 ./kqd_polaris
```

CUDA-Q baseline on four GPUs of one node:

```bash
nvq++ cudaQ_mqpu.cpp -o kqd_4gpu --target nvidia --target-option mqpu,fp64
echo "1.0 1.0 1.0 20" > input.txt            # one case per line: JX JY JZ nQ
./kqd_4gpu
```

The A5000 experiments are SLURM scripts: submit each `run*.sh` from its own folder in `Experiments/`
(`sbatch run.sh`). Each script builds its binary, writes a CSV next to itself and keeps per-run logs.
The input format is `JX JY JZ nQ [K] [n_T]` (defaults K = 4, n_T = 4).

## Reproducing the figures

| Figure of the paper | Script | Data |
|---|---|---|
| Fig. 1 (KQD loop and pipeline) | `Experiments/plot_kqd_diagram.py` | none |
| Figs. 2–12 | `Experiments/plot_paper_figs.py` (run from `Experiments/`) | the CSVs and logs of `Experiments/`, the Polaris values listed in the script |

`Experiments/Experiment2/exact_propagator_ref.py` separates the Trotter error from the Krylov error with the exact
propagator, and `Experiments/Experiment2/full_matrix_check.py` checks the first-row (Toeplitz) reconstruction against the
full projected matrices.

## Origin

The code started as the final project of the Parallel Programming course at the Department of Computational and Data
Sciences, IISc Bangalore, and was extended for the paper.

## Citation

```bibtex
@inproceedings{iyer2026evolve,
  author    = {Iyer, Aadithya and Shah, Nihar and Motamarri, Phani},
  title     = {Evolve Once, Measure Many: Accelerating Statevector Simulation of Krylov Quantum Diagonalisation
               on Distributed Multi-GPU Systems},
  booktitle = {IEEE International Conference on High Performance Computing, Data, and Analytics (HiPC)},
  year      = {2026}
}
```

## Acknowledgements

This research used resources of the Argonne Leadership Computing Facility, a U.S. Department of Energy (DOE) Office of
Science user facility at Argonne National Laboratory, under Contract No. DE-AC02-06CH11357. We thank the Department of
Computational and Data Sciences at IISc for access to its GPU cluster.
