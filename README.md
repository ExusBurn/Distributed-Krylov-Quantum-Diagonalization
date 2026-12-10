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

## Running the codes

Requirements: CUDA 11.8 or later, an MPI library, and CUDA-Q for the baselines (0.16.0 on the A5000 cluster, 0.14.2 on
Polaris). Python 3 with NumPy, SciPy and Matplotlib draws the figures.

All codes model the 1D Heisenberg chain with open boundaries and read their inputs from `input.txt`, one case per line,
`JX JY JZ nQ [K] [n_T]`. The reference state has one flipped spin, so the codes estimate the lowest energy of the
one-excitation sector and compare it with the exact value of that sector, which they also print.

### RTX A5000 teaching cluster (SLURM)

Each experiment folder holds a `params.txt` with its inputs (qubit range, repeats, couplings, K, n_T), set to the values
of the paper. Edit `params.txt`, then submit the script from its own folder. Each script builds its binary, writes
`input.txt` for every case, and writes a CSV next to itself with per-run logs in a `logs*` folder.

| Configuration | Folder | Submit | Output |
|---|---|---|---|
| Original emulator, one GPU | `Experiments/Experiment1` | `sbatch run.sh` | `e1_emulator_1gpu.csv` |
| Optimised emulator, one GPU | `Experiments/Experiment1` | `sbatch run_optimised.sh` | `e1_optimised_1gpu.csv` |
| CUDA-Q, one GPU, gate fusion on (default) | `Experiments/Experiment1` | `sbatch run_cudaq.sh` | `e1_cudaq_fused_1gpu.csv` |
| CUDA-Q, one GPU, gate fusion off | `Experiments/Experiment1` | `sbatch --export=ALL,FUSION=off run_cudaq.sh` | `e1_cudaq_nofuse_1gpu.csv` |
| Original emulator and CUDA-Q (fusion off and on), three nodes over MPI | `Experiments/Experiment1` | `sbatch run_cudaq_mpi.sh` | `e1_emulator_mpi3.csv`, `e1_cudaq_mpi3_nofuse.csv`, `e1_cudaq_mpi3_fused.csv` |
| Trotter error at fixed K | `Experiments/Experiment2` | `sbatch run.sh` | `e2_trotter_sweep.csv` |
| `cudaMalloc` latency and strong scaling, three nodes | `Experiments/Experiment3` | `sbatch run.sh` | `e3_malloc.csv`, `e3_scaling.csv` |

The scripts use the cluster's OpenMPI (`/usr/lib64/openmpi`) and CUDA (`/usr/local/cuda`); change the paths at the top
of a script if yours differ. `FUSION=off` turns CUDA-Q's gate fusion off with `CUDAQ_FUSION_MAX_QUBITS=0` and
`CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS=0`, so that CUDA-Q applies every gate on its own, as the emulator does.

CUDA-Q on the teaching cluster. Download the CUDA-Q 0.16.0 installer `install_cuda_quantum_cu12.x86_64` from
<https://github.com/NVIDIA/cuda-quantum/releases> and copy it to `/scratch/$USER/`. `run_cudaq.sh` uses an install in
`/scratch/$USER/cudaq` if there is one (`CUDAQ_HOME`); otherwise it installs CUDA-Q for the job on the node's local disk
from this file (`CUDAQ_INSTALLER`) and removes it at the end. `run_cudaq_mpi.sh` always installs it this way on each of
its nodes. The compute nodes have no CUDA 12 toolkit, so copy the CUDA 12 cuBLAS libraries
(`libcublas.so.12*`, `libcublasLt.so.12*`) to `/scratch/$USER/cuda_libs`.

### Polaris (ALCF, PBS)

Optimised emulator, one MPI rank per GPU (adjust the MPI include and library flags to your system):

```bash
module load cuda/12.9
cd Polaris_HiPC
nvcc -O3 -std=c++17 -arch=sm_80 -DCOARSEN=1 linebyline_polaris.cu -o kqd_polaris -lmpi
echo "1.0 1.0 1.0 20 5" > input.txt          # JX JY JZ nQ K
mpiexec -n 4 --ppn 4 ./kqd_polaris
```

CUDA-Q MQPU baseline on the four GPUs of one node (K = 5 and n_T = 4 are set in the code):

```bash
nvq++ cudaQ_mqpu.cpp -o kqd_4gpu --target nvidia --target-option mqpu,fp64
echo "1.0 1.0 1.0 20" > input.txt            # one case per line: JX JY JZ nQ
./kqd_4gpu                                   # writes kqd_results.txt
```

`Polaris_HiPC/logs/run_cudaq.sh` is the PBS script of the paper's CUDA-Q run (set the project and the work directory).
The paper's Polaris runs used CUDA-Q 0.14.2 at its default settings, with gate fusion on. To run with fusion off, export
the two variables above before `./kqd_4gpu` (checked with CUDA-Q 0.16.0). See `Polaris_HiPC/README.md` for the logs and
the exact sources of the paper's runs.

## Reproducing the figures

| Figure of the paper | Script | Data |
|---|---|---|
| Fig. 1 (KQD loop and pipeline) | `Experiments/plot_kqd_diagram.py` | none |
| Figs. 2–11 | `Experiments/plot_paper_figs.py` (run from `Experiments/`) | the CSVs and logs of `Experiments/`, the Polaris values listed in the script |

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

The repository was organised and documented with the help of Claude (Anthropic). The code and the results are those of
the paper.
