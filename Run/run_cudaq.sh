#!/bin/bash
# KQD of the 1D Heisenberg chain with the CUDA-Q baseline (Experiments/Experiment1/cudaq_mpi.cpp,
# nvidia target, fp64; the Krylov indices are split over the MPI ranks, one GPU per rank).
# Edit params.txt, then from this folder:  bash run_cudaq.sh
# The script submits itself to SLURM with NODES x GPUS_PER_NODE GPUs, builds the code with nvq++,
# runs it with gate fusion off or on (FUSION) and prints the KQD energy at every Krylov dimension.
# Run inside an existing allocation (salloc), it runs at once instead of submitting.

if [ -n "$RUN_DIR" ]; then HERE=$RUN_DIR; else HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
PARAMS=${PARAMS:-$HERE/params.txt}     # another settings file: PARAMS=/path/to/file bash run_cudaq.sh
[ -f "$PARAMS" ] || { echo "Settings file not found: $PARAMS (it must be on a file system the compute nodes see)"; exit 1; }
source "$PARAMS"
NRANKS=$((NODES * GPUS_PER_NODE))

# ---- submit ----
if [ -z "$SLURM_JOB_ID" ]; then
    mkdir -p "$HERE/logs"
    sbatch --job-name=kqd_cudaq --partition=$PARTITION --time=$TIME \
           --nodes=$NODES --ntasks-per-node=$GPUS_PER_NODE --gres=gpu:$GPUS_PER_NODE --cpus-per-task=4 \
           --output="$HERE/logs/cudaq_%j.out" --export=ALL,RUN_DIR="$HERE",PARAMS="$PARAMS" $EXTRA_SBATCH "$HERE/run_cudaq.sh"
    echo "Output: $HERE/logs/cudaq_<job id>.out"
    exit
fi

# ---- run (inside the job) ----
if [ -n "$MODULES" ]; then
    command -v module >/dev/null 2>&1 || { echo "MODULES is set but the module command is not available"; exit 1; }
    module load $MODULES || { echo "module load $MODULES FAILED"; exit 1; }
fi
REPO=$(cd "$HERE/.." && pwd)
WORK=$HERE/work/cudaq_fusion_${FUSION}_nQ${NQ}_K${K}_nT${NT}_$SLURM_JOB_ID
mkdir -p "$WORK" && cd "$WORK"

# CUDA-Q: the install in CUDAQ_HOME if there is one, otherwise installed from CUDAQ_INSTALLER on the
# local disk of every node of the job and removed at the end.
if [ ! -f "$CUDAQ_HOME/set_env.sh" ]; then
    [ -f "$CUDAQ_INSTALLER" ] || { echo "No CUDA-Q in $CUDAQ_HOME and no installer at $CUDAQ_INSTALLER"; exit 1; }
    NODE_TMP=/tmp/$USER.cudaq.$SLURM_JOB_ID
    [ -f ~/.bashrc ] && cp ~/.bashrc "$WORK/.bashrc.saved"      # the installer appends to ~/.bashrc
    srun --nodes=$SLURM_NNODES --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash -c "
      mkdir -p $NODE_TMP
      if TMPDIR=$NODE_TMP bash $CUDAQ_INSTALLER --accept -- --installpath $NODE_TMP/cudaq > $NODE_TMP/install.log 2>&1; then
        echo \"[cudaq] installed on \$(hostname)\"
      else
        echo \"[cudaq] install FAILED on \$(hostname)\"; tail -5 $NODE_TMP/install.log
      fi"
    [ -f "$WORK/.bashrc.saved" ] && cp "$WORK/.bashrc.saved" ~/.bashrc && rm -f "$WORK/.bashrc.saved"
    trap 'srun --nodes=$SLURM_NNODES --ntasks=$SLURM_NNODES --ntasks-per-node=1 rm -rf $NODE_TMP' EXIT
    CUDAQ_HOME=$NODE_TMP/cudaq
fi
source "$CUDAQ_HOME/set_env.sh"
export PATH=$MPI_HOME/bin:$PATH:$CUDA_HOME/bin
export LD_LIBRARY_PATH=$CUBLAS12_DIR:$MPI_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=$MPI_INCLUDE
if [ "$FUSION" = "off" ]; then
    export CUDAQ_FUSION_MAX_QUBITS=0 CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS=0   # every gate on its own
else
    unset CUDAQ_FUSION_MAX_QUBITS CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS       # CUDA-Q default fusion
fi

echo "============================================"
echo " Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, $NRANKS GPU(s): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " CUDA-Q : $(nvq++ --version 2>&1 | head -1)   gate fusion: $FUSION"
echo " nQ=$NQ  J=($JX, $JY, $JZ)  K=$K  n_T=$NT"
echo " Work folder: $WORK"
echo "============================================"

# fp64: the nvidia target defaults to single precision; the emulator is double precision.
nvq++ --target nvidia --target-option fp64 -I"$MPI_INCLUDE" -L"$MPI_HOME/lib" -lmpi \
      -o kqd_cudaq "$REPO/Experiments/Experiment1/cudaq_mpi.cpp" || { echo "[build] FAILED"; exit 1; }
if ldd kqd_cudaq | grep -q "not found"; then echo "[libs] MISSING:"; ldd kqd_cudaq | grep "not found"; exit 1; fi

echo "$JX $JY $JZ $NQ $K $NT" > input.txt          # JX JY JZ nQ K n_T
# One GPU per rank: each rank keeps only the GPU of its local index on the node.
BIND='L=${SLURM_LOCALID:-${OMPI_COMM_WORLD_LOCAL_RANK:-0}}; IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"
      if [ ${#D[@]} -gt 1 ]; then export CUDA_VISIBLE_DEVICES=${D[$L]}; elif [ ${#D[@]} -eq 0 ]; then export CUDA_VISIBLE_DEVICES=$L; fi
      exec "$@"'
if [ $NRANKS -eq 1 ]; then
    ./kqd_cudaq 2>&1 | tee cudaq.log
else
    $MPI_LAUNCH -n $NRANKS bash -c "$BIND" bash ./kqd_cudaq 2>&1 | tee cudaq.log
fi

echo ""
{ echo "KQD convergence, CUDA-Q (gate fusion $FUSION): nQ=$NQ  J=($JX, $JY, $JZ)  K=$K  n_T=$NT  GPUs=$NRANKS"
  grep -E "Exact \(classical\)|^ +K=[0-9]+ +E0=" kqd_results.txt
  grep -E "^TOTAL" cudaq.log | tail -1; } | tee convergence.txt
