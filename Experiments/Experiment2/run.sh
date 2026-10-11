#!/bin/bash
#SBATCH --job-name=kqd_e2_trotter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=debug
#SBATCH --exclude=node5
#SBATCH --output=kqd_e2_%j.out
#SBATCH --error=kqd_e2_%j.err

# Experiment 2: Trotterisation error at fixed Krylov dimension.
# The emulator of Experiment 1 (same source, ../Experiment1/linebyline.cu) is
# run on one RTX A5000 at K = 4 and J = 0.5 for several sizes, with the number
# of Trotter steps per evolution n_T doubled from 1 to 32. Everything else (dt,
# reference state, Toeplitz fill, GEVP solver) is unchanged, so E0(K) moves only
# with the Trotter error. exact_propagator_ref.py then computes, on a laptop,
# the same KQD estimate with the exact propagator e^{-iH k dt}, which is the
# n_T -> infinity limit, and the exact ground-state energy of the sector.
# Submit from this folder:  sbatch run.sh

export PATH=/usr/lib64/openmpi/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=/usr/include/openmpi-x86_64

SRCDIR=${SLURM_SUBMIT_DIR:-$(pwd)}
SOURCE=$SRCDIR/../Experiment1/linebyline.cu
BINARY=$SRCDIR/kqd_e2
LOGDIR=$SRCDIR/logs
NQ_LIST=${NQ_LIST:-"10 16 20"}
NT_LIST=${NT_LIST:-"1 2 4 8 16 32"}

echo "============================================"
echo " Job ID : $SLURM_JOB_ID"
echo " Nodes  : $SLURM_NODELIST"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Start  : $(date)"
echo "============================================"

cd $SRCDIR
mkdir -p $LOGDIR

MPI_COMPILE=$(mpicxx --showme:compile | tr ' ' '\n' | grep -v '^-pthread$' | xargs)
MPI_LINK=$(mpicxx --showme:link \
    | tr ' ' '\n' \
    | grep -v '^-pthread$' \
    | sed 's/^-Wl,\(.*\)/-Xlinker \1/' \
    | xargs)

echo "[build] Compiling ../Experiment1/linebyline.cu..."
nvcc -std=c++17 -O3 -arch=sm_86 \
     -Xcompiler "-fopenmp,-pthread" \
     $MPI_COMPILE $MPI_LINK \
     ${SOURCE} -o ${BINARY} \
  && echo "[build] OK" \
  || { echo "[build] FAILED"; exit 1; }

# One row per (nQ, n_T); E0 at every Krylov dimension K = 1..4
RESULTS=$SRCDIR/e2_trotter_sweep.csv
echo "nQ,nT,JX,JY,JZ,E0_exact,E0_K1,E0_K2,E0_K3,E0_K4,compute_ms" > $RESULTS

JX=0.5; JY=0.5; JZ=0.5; K=4

for nQ in $NQ_LIST; do
  for nT in $NT_LIST; do

    echo ""
    echo "-----------------------------------------"
    echo " nQ=$nQ  nT=$nT  J=$JX  K=$K"
    echo "-----------------------------------------"

    echo "$JX $JY $JZ $nQ $K $nT" > $SRCDIR/input.txt
    LOG=$LOGDIR/e2_nQ${nQ}_nT${nT}.log

    ${BINARY} | tee $LOG        # one rank, no srun step needed
    cp $SRCDIR/qkd_results.txt $LOGDIR/qkd_results_nQ${nQ}_nT${nT}.txt

    COMPUTE_MS=$(grep "^TOTAL" $LOG | sed 's/.*ms=//')
    E0_exact=$(grep "Classical exact E0" $SRCDIR/qkd_results.txt | awk '{print $NF}')
    ROW="$nQ,$nT,$JX,$JY,$JZ,$E0_exact"
    for k in 1 2 3 4; do
      E=$(grep "K=$k " $SRCDIR/qkd_results.txt | tail -1 | awk '{print $2}' | sed 's/E0=//')
      ROW="$ROW,$E"
    done
    echo "$ROW,$COMPUTE_MS" >> $RESULTS
    echo " $ROW,$COMPUTE_MS"

  done
done

echo ""
echo "============================================"
echo " EXPERIMENT 2 COMPLETE"
echo " Results: $RESULTS"
cat $RESULTS
echo " Next: copy e2_trotter_sweep.csv and logs/ to the laptop and run"
echo "       python exact_propagator_ref.py"
echo " End: $(date)"
echo "============================================"
