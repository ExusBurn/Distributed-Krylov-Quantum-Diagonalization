#!/bin/bash
#SBATCH --job-name=kqd_mpi3
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=debug
#SBATCH --exclude=node5
#SBATCH --output=kqd_mpi3_%j.out
#SBATCH --error=kqd_mpi3_%j.err

# Three nodes, one RTX A5000 each, same nQ sweep for three codes in one allocation:
#   1. the original emulator (linebyline.cu) on 3 MPI ranks
#   2. CUDA-Q 0.16.0 fp64 with the Krylov indices split over 3 MPI ranks (cudaq_mpi.cpp),
#      gate fusion OFF
#   3. the same with gate fusion ON (CUDA-Q default)
# The three runs are interleaved for every (nQ, repeat) so they see the same conditions.
# Submit from this folder:  sbatch run_cudaq_mpi.sh

SRCDIR=${SLURM_SUBMIT_DIR:-$(pwd)}
cd $SRCDIR
NRANKS=${SLURM_NTASKS:-3}
source $SRCDIR/params.txt      # inputs: edit params.txt in this folder
NQ_MIN=$MPI_NQ_MIN; NQ_MAX=$MPI_NQ_MAX
LAUNCH=${LAUNCH:-"srun --mpi=pmix -n $NRANKS"}

# ---- CUDA-Q on every node's local disk (scratch quota is too small), removed at the end ----
CUDAQ_INSTALLER=${CUDAQ_INSTALLER:-/scratch/$USER/install_cuda_quantum_cu12.x86_64}
NODE_TMP=/tmp/$USER.cudaq.$SLURM_JOB_ID
[ -f ~/.bashrc ] && cp ~/.bashrc $SRCDIR/.bashrc.saved.$SLURM_JOB_ID
echo "[cudaq] node-local install on $SLURM_JOB_NODELIST"
srun --nodes=$SLURM_NNODES --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash -c "
  mkdir -p $NODE_TMP
  if TMPDIR=$NODE_TMP bash $CUDAQ_INSTALLER --accept -- --installpath $NODE_TMP/cudaq > $NODE_TMP/install.log 2>&1; then
    echo \"[cudaq] installed on \$(hostname)\"
  else
    echo \"[cudaq] install FAILED on \$(hostname)\"; tail -5 $NODE_TMP/install.log
  fi"
# the installer appends lines to ~/.bashrc on every node, restore it
if [ -f $SRCDIR/.bashrc.saved.$SLURM_JOB_ID ]; then
  cp $SRCDIR/.bashrc.saved.$SLURM_JOB_ID ~/.bashrc && rm -f $SRCDIR/.bashrc.saved.$SLURM_JOB_ID
fi
cleanup() { srun --nodes=$SLURM_NNODES --ntasks=$SLURM_NNODES --ntasks-per-node=1 rm -rf $NODE_TMP; }
trap cleanup EXIT
[ -f $NODE_TMP/cudaq/set_env.sh ] || { echo "[cudaq] no install found, abort"; exit 1; }
source $NODE_TMP/cudaq/set_env.sh

export PATH=/usr/lib64/openmpi/bin:$PATH:/usr/local/cuda/bin
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=/usr/include/openmpi-x86_64
# cuBLAS 12 for the nvidia target (compute nodes have CUDA 11.8 only)
export LD_LIBRARY_PATH=/scratch/$USER/cuda_libs:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

echo "============================================"
echo " Job ID : $SLURM_JOB_ID   Nodes: $SLURM_JOB_NODELIST   Ranks: $NRANKS"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo " CUDA-Q : $(nvq++ --version 2>&1 | head -1)"
echo " Start  : $(date)"
echo "============================================"

# ---- build ----
EMU=$SRCDIR/kqd_e1_mpi3
CQ=$SRCDIR/kqd_cudaq_mpi
MPI_COMPILE=$(mpicxx --showme:compile | tr ' ' '\n' | grep -v '^-pthread$' | xargs)
MPI_LINK=$(mpicxx --showme:link | tr ' ' '\n' | grep -v '^-pthread$' \
           | sed 's/^-Wl,\(.*\)/-Xlinker \1/' | xargs)
echo "[build] emulator (nvcc)"
nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler "-fopenmp,-pthread" $MPI_COMPILE $MPI_LINK \
     $SRCDIR/linebyline.cu -o $EMU || { echo "[build] emulator FAILED"; exit 1; }
echo "[build] CUDA-Q (nvq++ --target nvidia --target-option fp64)"
nvq++ --target nvidia --target-option fp64 -I/usr/include/openmpi-x86_64 \
      -L/usr/lib64/openmpi/lib -lmpi -o $CQ $SRCDIR/cudaq_mpi.cpp \
  || { echo "[build] CUDA-Q FAILED"; exit 1; }
if ldd $CQ | grep -q "not found"; then echo "[libs] MISSING:"; ldd $CQ | grep "not found"; exit 1; fi
echo "[libs] all found ($(ldd $CQ | grep -o 'libnvqir-custatevec-fp[0-9]*' | head -1))"

# ---- results ----
LOGDIR=$SRCDIR/logs_mpi3; mkdir -p $LOGDIR
WORK=$SRCDIR/work_mpi3;   mkdir -p $WORK
R_EMU=$SRCDIR/e1_emulator_mpi3.csv
R_OFF=$SRCDIR/e1_cudaq_mpi3_nofuse.csv
R_ON=$SRCDIR/e1_cudaq_mpi3_fused.csv
for f in $R_EMU $R_OFF $R_ON; do echo "nQ,rep,ranks,K,nT,E0_kqd,compute_ms" > $f; done
cd $WORK

for nQ in $(seq $NQ_MIN $NQ_MAX); do
  for rep in $(seq 1 $REPEATS); do
    echo ""
    echo "----- nQ=$nQ  rep=$rep -----"
    echo "$JX $JY $JZ $nQ $K $NT" > $WORK/input.txt

    # 1. emulator, 3 ranks
    LOG=$LOGDIR/emulator_nQ${nQ}_rep${rep}.log
    $LAUNCH $EMU > $LOG 2>&1
    cp $WORK/qkd_results.txt $LOGDIR/qkd_results_nQ${nQ}_rep${rep}.txt 2>/dev/null
    MS=$(grep "^TOTAL" $LOG | sed 's/.*ms=//')
    E0=$(grep "K=$K " $WORK/qkd_results.txt | tail -1 | awk '{print $2}' | sed 's/E0=//')
    echo "$nQ,$rep,$NRANKS,$K,$NT,$E0,$MS" >> $R_EMU
    echo " emulator           : $MS ms  E0=$E0"

    # 2. and 3. CUDA-Q with Krylov indices over 3 ranks, fusion off and on
    for FUSION in off on; do
      if [ "$FUSION" = "off" ]; then
        export CUDAQ_FUSION_MAX_QUBITS=0 CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS=0; RES=$R_OFF; TAG=nofuse
      else
        unset CUDAQ_FUSION_MAX_QUBITS CUDAQ_FUSION_DIAGONAL_GATE_MAX_QUBITS; RES=$R_ON; TAG=fused
      fi
      LOG=$LOGDIR/cudaq_${TAG}_nQ${nQ}_rep${rep}.log
      $LAUNCH $CQ > $LOG 2>&1
      cp $WORK/kqd_results.txt $LOGDIR/kqd_results_${TAG}_nQ${nQ}_rep${rep}.txt 2>/dev/null
      MS=$(grep "TOTAL" $LOG | tail -1 | sed 's/.*ms=//')
      E0=$(grep "KQD   (K=" $WORK/kqd_results.txt | tail -1 | awk '{print $NF}')
      echo "$nQ,$rep,$NRANKS,$K,$NT,$E0,$MS" >> $RES
      echo " CUDA-Q fusion $FUSION  : $MS ms  E0=$E0"
    done
  done
done

echo ""
echo "============================================"
echo " DONE $(date)"
for f in $R_EMU $R_OFF $R_ON; do echo "== $f"; cat $f; done
echo "============================================"
