#!/bin/bash
# KQD of the 1D Heisenberg chain with the CUDA + MPI emulator (Polaris_HiPC/linebyline_polaris.cu).
# Edit params.txt, then from this folder:  bash run_emulator.sh
# The script submits itself to SLURM with NODES x GPUS_PER_NODE GPUs (one MPI rank per GPU),
# builds the emulator, runs it and prints the KQD energy at every Krylov dimension.
# Run inside an existing allocation (salloc), it runs at once instead of submitting.

if [ -n "$RUN_DIR" ]; then HERE=$RUN_DIR; else HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); fi
PARAMS=${PARAMS:-$HERE/params.txt}     # another settings file: PARAMS=/path/to/file bash run_emulator.sh
[ -f "$PARAMS" ] || { echo "Settings file not found: $PARAMS (it must be on a file system the compute nodes see)"; exit 1; }
source "$PARAMS"
NRANKS=$((NODES * GPUS_PER_NODE))

# ---- submit ----
if [ -z "$SLURM_JOB_ID" ]; then
    mkdir -p "$HERE/logs"
    sbatch --job-name=kqd_emulator --partition=$PARTITION --time=$TIME \
           --nodes=$NODES --ntasks-per-node=$GPUS_PER_NODE --gres=gpu:$GPUS_PER_NODE --cpus-per-task=1 \
           --output="$HERE/logs/emulator_%j.out" --export=ALL,RUN_DIR="$HERE",PARAMS="$PARAMS" $EXTRA_SBATCH "$HERE/run_emulator.sh"
    echo "Output: $HERE/logs/emulator_<job id>.out"
    exit
fi

# ---- run (inside the job) ----
if [ -n "$MODULES" ]; then
    command -v module >/dev/null 2>&1 || { echo "MODULES is set but the module command is not available"; exit 1; }
    module load $MODULES || { echo "module load $MODULES FAILED"; exit 1; }
fi
REPO=$(cd "$HERE/.." && pwd)
export PATH=$MPI_HOME/bin:$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$MPI_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=$MPI_INCLUDE
WORK=$HERE/work/emulator_nQ${NQ}_K${K}_nT${NT}_$SLURM_JOB_ID
mkdir -p "$WORK" && cd "$WORK"

echo "============================================"
echo " Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, $NRANKS GPU(s): $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " nQ=$NQ  J=($JX, $JY, $JZ)  K=$K  n_T=$NT"
echo " Work folder: $WORK"
echo "============================================"

MPI_COMPILE=$(mpicxx --showme:compile | tr ' ' '\n' | grep -v '^-pthread$' | xargs)
MPI_LINK=$(mpicxx --showme:link | tr ' ' '\n' | grep -v '^-pthread$' | sed 's/^-Wl,\(.*\)/-Xlinker \1/' | xargs)
nvcc -std=c++17 -O3 -arch=$GPU_ARCH -DCOARSEN=1 -Xcompiler "-fopenmp,-pthread" $MPI_COMPILE $MPI_LINK \
     "$REPO/Polaris_HiPC/linebyline_polaris.cu" -o kqd_emulator || { echo "[build] FAILED"; exit 1; }

echo "$JX $JY $JZ $NQ $K $NT" > input.txt          # JX JY JZ nQ K n_T
export GROUND_STATE_REPORT=all                    # print the energy at every K
export RESULTS_FILE=$WORK/results.txt
# One GPU per rank: each rank keeps only the GPU of its local index on the node.
BIND='L=${SLURM_LOCALID:-${OMPI_COMM_WORLD_LOCAL_RANK:-0}}; IFS=, read -ra D <<< "${CUDA_VISIBLE_DEVICES:-}"
      if [ ${#D[@]} -gt 1 ]; then export CUDA_VISIBLE_DEVICES=${D[$L]}; elif [ ${#D[@]} -eq 0 ]; then export CUDA_VISIBLE_DEVICES=$L; fi
      exec "$@"'
if [ $NRANKS -eq 1 ]; then
    ./kqd_emulator 2>&1 | tee emulator.log
else
    $MPI_LAUNCH -n $NRANKS bash -c "$BIND" bash ./kqd_emulator 2>&1 | tee emulator.log
fi

echo ""
{ echo "KQD convergence, emulator: nQ=$NQ  J=($JX, $JY, $JZ)  K=$K  n_T=$NT  GPUs=$NRANKS"
  grep -E "Classical exact E0|^ *K=[0-9]+ +(E0=|instability)|Wall time" emulator.log; } | tee convergence.txt
