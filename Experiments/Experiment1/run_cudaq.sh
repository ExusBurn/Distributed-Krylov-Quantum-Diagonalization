#!/bin/bash
#SBATCH --job-name=kqd_e1_cudaq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=debug
#SBATCH --exclude=node5
#SBATCH --output=kqd_e1_cudaq_%j.out
#SBATCH --error=kqd_e1_cudaq_%j.err

# Experiment 1, CUDA-Q side: single node, single RTX A5000, nvidia target.
# Same sweep as run.sh (nQ = 10..26, REPEATS runs per size) and the same timed
# region (the circuit loop, printed as "TOTAL ... ms="). No profiler is attached,
# since nsys distorts the timing. Submit from this folder:  sbatch run_cudaq.sh

# CUDA-Q install prefix (the folder that holds bin/nvq++). Override with
#   sbatch --export=ALL,CUDAQ_HOME=/path/to/cudaq run_cudaq.sh
CUDAQ_HOME=${CUDAQ_HOME:-/scratch/$USER/cudaq}

# If CUDA-Q is not installed there, install it for this job only on the node's
# local disk (no scratch quota there) from the standalone installer, and remove
# it when the job ends. CUDAQ_INSTALLER is the installer file on shared storage.
CUDAQ_INSTALLER=${CUDAQ_INSTALLER:-/scratch/$USER/install_cuda_quantum_cu12.x86_64}
if [ ! -f "$CUDAQ_HOME/set_env.sh" ] && [ -f "$CUDAQ_INSTALLER" ]; then
    NODE_TMP=/tmp/$USER.cudaq.$SLURM_JOB_ID
    mkdir -p $NODE_TMP
    trap 'rm -rf "$NODE_TMP"' EXIT
    echo "[cudaq] node-local install into $NODE_TMP ($(df -h /tmp | tail -1 | awk '{print $4}') free on /tmp)"
    # The installer appends a line to the shell profile; keep ~/.bashrc unchanged.
    [ -f ~/.bashrc ] && cp ~/.bashrc $NODE_TMP/bashrc.saved
    TMPDIR=$NODE_TMP bash "$CUDAQ_INSTALLER" --accept -- --installpath $NODE_TMP/cudaq > $NODE_TMP/install.log 2>&1 \
      || { echo "[cudaq] install FAILED"; tail -20 $NODE_TMP/install.log; exit 1; }
    [ -f $NODE_TMP/bashrc.saved ] && cp $NODE_TMP/bashrc.saved ~/.bashrc
    CUDAQ_HOME=$NODE_TMP/cudaq
    echo "[cudaq] installed"
fi
if [ -f "$CUDAQ_HOME/set_env.sh" ]; then
    source "$CUDAQ_HOME/set_env.sh"          # sets PATH, libraries and CUDA_QUANTUM_PATH
else
    export PATH=$CUDAQ_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDAQ_HOME/lib:$LD_LIBRARY_PATH
fi
command -v nvq++ >/dev/null || { echo "nvq++ not found under $CUDAQ_HOME/bin; set CUDAQ_HOME"; exit 1; }
export PATH=/usr/lib64/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:$LD_LIBRARY_PATH
# The nvidia target loads cuBLAS from the system CUDA install. The compute nodes
# have only the driver, so cuBLAS is also taken from a copy on shared scratch.
export LD_LIBRARY_PATH=/scratch/$USER/cuda_libs:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Gate fusion. CUDA-Q 0.16 fuses neighbouring gates into dense blocks by default;
# the emulator applies every gate on its own. FUSION=off turns CUDA-Q's fusion off
# (0.16: a non-positive value selects direct, gate-by-gate execution), so both codes
# do the same gate-level work. Submit:  sbatch --export=ALL,FUSION=off run_cudaq.sh
FUSION=${FUSION:-on}
if [ "$FUSION" = "off" ]; then
    export CUDAQ_FUSION_MAX_QUBITS=0 CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS=0
    TAG=_nofuse
else
    unset CUDAQ_FUSION_MAX_QUBITS CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS
    TAG=_fused
fi

SRCDIR=${SLURM_SUBMIT_DIR:-$(pwd)}
SOURCE=$SRCDIR/cudaq_1gpu.cpp
BINARY=$SRCDIR/kqd_cudaq_1gpu$TAG
LOGDIR=$SRCDIR/logs_cudaq$TAG
REPEATS=${REPEATS:-3}
NQ_MIN=${NQ_MIN:-10}
NQ_MAX=${NQ_MAX:-26}

echo "============================================"
echo " Job ID : $SLURM_JOB_ID"
echo " Nodes  : $SLURM_NODELIST"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo " nvq++  : $(which nvq++)"
echo " CUDA-Q : $(nvq++ --version 2>&1 | head -1)"
echo " Fusion : $FUSION (CUDAQ_FUSION_MAX_QUBITS=${CUDAQ_FUSION_MAX_QUBITS:-default}, CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS=${CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS:-default})"
echo " Start  : $(date)"
echo "============================================"

cd $SRCDIR
mkdir -p $LOGDIR

# Each script runs in its own working folder, so the three Experiment 1 jobs
# can be submitted together without overwriting each other's input.txt.
WORK=$SRCDIR/work_cudaq$TAG
mkdir -p $WORK

# fp64: the nvidia target defaults to single precision; the emulator is double.
echo "[build] nvq++ --target nvidia --target-option fp64 ..."
nvq++ --target nvidia --target-option fp64 -o "$BINARY" "$SOURCE" \
  && echo "[build] OK" \
  || { echo "[build] FAILED"; exit 1; }
if ldd "$BINARY" | grep -q "not found"; then
    echo "[libs] MISSING:"; ldd "$BINARY" | grep "not found"; exit 1
fi
echo "[libs] all shared libraries found ($(ldd "$BINARY" | grep -o 'libnvqir-custatevec-fp[0-9]*' | head -1))"

RESULTS=$SRCDIR/e1_cudaq${TAG}_1gpu.csv
echo "nQ,rep,JX,JY,JZ,K,nT,E0_exact,E0_kqd,abs_err,compute_ms,case_wall_s" > $RESULTS

JX=0.5; JY=0.5; JZ=0.5; K=4; NT=4

cd $WORK

for nQ in $(seq $NQ_MIN $NQ_MAX); do
  for rep in $(seq 1 $REPEATS); do

    echo ""
    echo "-----------------------------------------"
    echo " nQ=$nQ  rep=$rep  J=$JX  K=$K  nT=$NT"
    echo "-----------------------------------------"

    echo "$JX $JY $JZ $nQ $K $NT" > $WORK/input.txt
    LOG=$LOGDIR/cudaq_nQ${nQ}_rep${rep}.log

    "$BINARY" | tee $LOG
    cp $WORK/kqd_results.txt $LOGDIR/kqd_results_nQ${nQ}_rep${rep}.txt

    COMPUTE_MS=$(grep "^TOTAL" $LOG | sed 's/.*ms=//')
    E0_exact=$(grep "Exact (classical):" $WORK/kqd_results.txt | tail -1 | awk '{print $NF}')
    E0_kqd=$(grep "KQD   (K=" $WORK/kqd_results.txt | tail -1 | awk '{print $NF}')
    ABS_ERR=$(grep "|Error|:" $WORK/kqd_results.txt | tail -1 | awk '{print $NF}')
    CASE_S=$(grep -o "wall time: [0-9.]* s" $WORK/kqd_results.txt | tail -1 | awk '{print $3}')

    echo "$nQ,$rep,$JX,$JY,$JZ,$K,$NT,$E0_exact,$E0_kqd,$ABS_ERR,$COMPUTE_MS,$CASE_S" >> $RESULTS
    echo " compute time: ${COMPUTE_MS} ms   E0_kqd=$E0_kqd   E0_exact=$E0_exact"

  done
done

echo ""
echo "============================================"
echo " EXPERIMENT 1 (CUDA-Q) COMPLETE"
echo " Results: $RESULTS"
cat $RESULTS
echo " End: $(date)"
echo "============================================"
