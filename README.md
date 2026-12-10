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
| `Run/` | Two run files, `run_emulator.sh` and `run_cudaq.sh`, and their settings file `params.txt`, for KQD runs with your own settings. |
| `Polaris_HiPC/` | The optimised emulator (`linebyline_polaris.cu`) and the CUDA-Q MQPU baseline (`cudaQ_mqpu.cpp`) of the Polaris experiments; `as_run/` holds the exact sources that produced the paper's Polaris numbers; `logs/` the CUDA-Q run. See its README. |
| `Experiments/` | The camera-ready experiments on the RTX A5000 cluster (Experiment 1: one GPU and three nodes; Experiment 2: Trotter error; Experiment 3: `cudaMalloc` latency and strong scaling), and the scripts that draw the paper's figures. See its README. |
| `ParallelEmulation/` | The original CUDA+MPI emulator (`linebyline.cu`) and its profiling version. |
| `ParallelEmulationCPU/` | The OpenMP+MPI CPU port (`kqd_openmp.cpp`). |
| `CUDAQ/` | The first CUDA-Q baseline (`CUDAQ.cpp`). |
| `Output_Plots/` | Plotting scripts and Nsight Systems kernel summaries of the original runs. |
| `Extensions/` | Earlier variants of the emulator and a classical KQD reference, not used for the paper. |

## Requirements

CUDA 11.8 or later and an MPI library for the emulator, CUDA-Q for the baselines (0.16.0 on the A5000 cluster, 0.14.2 on
Polaris), and Python 3 with NumPy, SciPy and Matplotlib for the figures. All codes model the 1D Heisenberg chain with
open boundaries and read their inputs from `input.txt`, one case per line, `JX JY JZ nQ [K] [n_T]`.

## Running KQD for your own settings

`Run/` holds two run files for a SLURM cluster, one for each code, and one settings file, `Run/params.txt`. Edit
`params.txt`, then submit from `Run/`:

```bash
cd Run
bash run_emulator.sh     # the CUDA + MPI emulator (Polaris_HiPC/linebyline_polaris.cu)
bash run_cudaq.sh        # the CUDA-Q baseline (Experiments/Experiment1/cudaq_mpi.cpp)
```

| Setting in `params.txt` | Meaning |
|---|---|
| `NQ` | number of qubits (spins) of the chain |
| `JX`, `JY`, `JZ` | couplings; keep `JX = JY`, which the efficient Hadamard test of the codes requires |
| `K` | Krylov dimension (the emulator accepts up to 64) |
| `NT` | Trotter steps per Krylov index |
| `NODES`, `GPUS_PER_NODE` | resources: one MPI rank per GPU; the Krylov indices 1, ..., K − 1 are split over the ranks |
| `FUSION` | CUDA-Q only: gate fusion `off` (every gate applied on its own, as in the emulator) or `on` (CUDA-Q's default) |
| site settings | partition, time limit, `GPU_ARCH` (`sm_86` RTX A5000, `sm_80` A100, `sm_70` V100), modules to load (`MODULES`, for example `cuda/12.6`), CUDA, OpenMPI and CUDA-Q paths, MPI launcher |

Each script submits itself with `sbatch` for `NODES` nodes with `GPUS_PER_NODE` GPUs each, builds its code, writes
`input.txt` and runs it. Run inside an allocation (`salloc`), it starts at once. The job output is
`Run/logs/<code>_<job id>.out`, and the job's folder in `Run/work/` holds the input, the program output and
`convergence.txt`, which lists the KQD energy at every Krylov dimension and the exact value. A job reads `params.txt`
when it starts, so do not edit the file while a job is still queued. To keep several settings files, pass one with
`PARAMS=/path/to/file bash run_emulator.sh`; the file must be on a file system that the compute nodes see (not `/tmp`). The emulator needs about 3.5 statevectors of nQ + 1 qubits per GPU, so it
runs up to nQ = 27 on a 24 GB RTX A5000 and nQ = 28 on a 40 GB A100.

For these runs, `Polaris_HiPC/linebyline_polaris.cu` reads an optional n_T from `input.txt` (4 by default) and accepts
K up to 64 and any number of GPUs. With the inputs of the paper it runs exactly as before, and
`Polaris_HiPC/as_run/` keeps the sources of the paper's Polaris runs.

**Krylov dimension and Trotter steps.** Krylov index k applies n_T Trotter steps of size k dt/n_T, so the step grows
with k, and n_T has to grow with K. For example, for nQ = 12 and J = 1 the estimate at K = 20 is 3.648 with n_T = 4,
2.950 with n_T = 16 and 3.139 with n_T = 64, against 3.141 with the exact propagator and 3.136 for the exact energy of
the sector (sector model of `Experiments/Experiment2/exact_propagator_ref.py`). Increase n_T until the energies no
longer change.

**Which energy is computed.** The reference state flips the middle qubit (qubit nQ/2 + 1). For JX = JY the Hamiltonian
conserves the number of flipped spins, so the Krylov space stays in the single-particle (one-excitation) sector, and the
codes converge to the lowest energy of that sector, which they also print as the exact reference. This is the setting
of the paper, and it is not the ground state of the chain. To observe convergence to the true ground state, we suggest
changing the reference state in the codes to the Néel state |0101...⟩ and increasing the Krylov dimension. The exact
reference then has to be the ground-state energy of the S_z = 0 sector (exact diagonalisation for small nQ), and
dt = π/‖H‖ has to use the norm of H in that sector.

### Setting up CUDA-Q on the teaching cluster

Download the CUDA-Q 0.16.0 installer `install_cuda_quantum_cu12.x86_64` from
<https://github.com/NVIDIA/cuda-quantum/releases> and copy it to `/scratch/$USER/`. `Run/run_cudaq.sh` and
`Experiments/Experiment1/run_cudaq.sh` use an install in `/scratch/$USER/cudaq` if there is one (`CUDAQ_HOME`);
otherwise they install CUDA-Q for the job on the local disk of each node from this file (`CUDAQ_INSTALLER`) and remove
it at the end. `Experiments/Experiment1/run_cudaq_mpi.sh` always installs it this way. The compute nodes have no CUDA 12
toolkit, so copy the CUDA 12 cuBLAS libraries (`libcublas.so.12*`, `libcublasLt.so.12*`) to `/scratch/$USER/cuda_libs`.

## Reproducing the paper's experiments

The scripts below are the run files of the paper's experiments. They use the same codes as `Run/`.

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

The other folders keep the earlier runs: `ParallelEmulation/run.sh` (the Nsight Systems profile of the original
emulator at nQ = 16 on three nodes, Fig. 7) and `ParallelEmulationCPU/run.sh` (the OpenMP thread sweep of the CPU
port, quoted in the text) set their inputs at the top of the script, and `CUDAQ/run.sh` (the first CUDA-Q baseline)
reads `CUDAQ/input.txt`.

### Polaris (ALCF, PBS)

There are no run files for Polaris; the paper's runs used the commands below. For your own settings, write `input.txt`
from the values of `Run/params.txt` (`echo "$JX $JY $JZ $NQ $K $NT" > input.txt` for the emulator; the MQPU baseline
reads only `JX JY JZ nQ`).

Optimised emulator, one MPI rank per GPU (adjust the MPI include and library flags to your system):

```bash
module load cuda/12.9
cd Polaris_HiPC
nvcc -O3 -std=c++17 -arch=sm_80 -DCOARSEN=1 linebyline_polaris.cu -o kqd_polaris -lmpi
echo "1.0 1.0 1.0 20 5" > input.txt          # JX JY JZ nQ K [n_T]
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
