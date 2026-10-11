#!/bin/bash
#SBATCH --job-name=kqd_e1_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=debug
#SBATCH --exclude=node5
#SBATCH --output=kqd_e1_%j.out
#SBATCH --error=kqd_e1_%j.err

# Experiment 1, emulator side: single node, single RTX A5000.
# Sweeps nQ = 10..26, REPEATS runs per size, so the emulator can be compared
# against CUDA-Q (run_cudaq.sh) on identical hardware. Timing is the in-program
# timer around the compute region ("TOTAL ... ms="), the same region the CUDA-Q
# script times. Submit from this folder:  sbatch run.sh

export PATH=/usr/lib64/openmpi/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=/usr/include/openmpi-x86_64

SRCDIR=${SLURM_SUBMIT_DIR:-$(pwd)}
SOURCE=$SRCDIR/linebyline.cu
BINARY=$SRCDIR/kqd_e1
LOGDIR=$SRCDIR/logs_emulator
REPEATS=${REPEATS:-3}
NQ_MIN=${NQ_MIN:-10}
NQ_MAX=${NQ_MAX:-26}

echo "============================================"
echo " Job ID : $SLURM_JOB_ID"
echo " Nodes  : $SLURM_NODELIST"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " nvcc   : $(nvcc --version | tail -1)"
echo " Start  : $(date)"
echo "============================================"

cd $SRCDIR
mkdir -p $LOGDIR

# Each script runs in its own working folder, so the three Experiment 1 jobs
# can be submitted together without overwriting each other's input.txt.
WORK=$SRCDIR/work_emulator
mkdir -p $WORK

#  Build
MPI_COMPILE=$(mpicxx --showme:compile | tr ' ' '\n' | grep -v '^-pthread$' | xargs)
MPI_LINK=$(mpicxx --showme:link \
    | tr ' ' '\n' \
    | grep -v '^-pthread$' \
    | sed 's/^-Wl,\(.*\)/-Xlinker \1/' \
    | xargs)

echo "[build] Compiling linebyline.cu..."
nvcc -std=c++17 -O3 -arch=sm_86 \
     -Xcompiler "-fopenmp,-pthread" \
     $MPI_COMPILE $MPI_LINK \
     ${SOURCE} -o ${BINARY} \
  && echo "[build] OK" \
  || { echo "[build] FAILED"; exit 1; }

#  Results file: one row per run
RESULTS=$SRCDIR/e1_emulator_1gpu.csv
echo "nQ,rep,JX,JY,JZ,K,nT,E0_exact,E0_kqd,abs_err,compute_ms" > $RESULTS

#  Sweep parameters (the A5000 configuration in the paper)
JX=0.5; JY=0.5; JZ=0.5; K=4; NT=4

cd $WORK

for nQ in $(seq $NQ_MIN $NQ_MAX); do
  for rep in $(seq 1 $REPEATS); do

    echo ""
    echo "-----------------------------------------"
    echo " nQ=$nQ  rep=$rep  J=$JX  K=$K  nT=$NT"
    echo "-----------------------------------------"

    echo "$JX $JY $JZ $nQ $K $NT" > $WORK/input.txt
    LOG=$LOGDIR/emulator_nQ${nQ}_rep${rep}.log

    ${BINARY} | tee $LOG        # one rank, no srun step needed
    cp $WORK/qkd_results.txt $LOGDIR/qkd_results_nQ${nQ}_rep${rep}.txt

    COMPUTE_MS=$(grep "^TOTAL" $LOG | sed 's/.*ms=//')
    E0_exact=$(grep "Classical exact E0" $WORK/qkd_results.txt | awk '{print $NF}')
    E0_kqd=$(grep "K=$K " $WORK/qkd_results.txt | tail -1 | awk '{print $2}' | sed 's/E0=//')
    ABS_ERR=$(grep "K=$K " $WORK/qkd_results.txt | tail -1 | awk '{print $3}' | sed 's/|err|=//')

    echo "$nQ,$rep,$JX,$JY,$JZ,$K,$NT,$E0_exact,$E0_kqd,$ABS_ERR,$COMPUTE_MS" >> $RESULTS
    echo " compute time: ${COMPUTE_MS} ms   E0_kqd=$E0_kqd   E0_exact=$E0_exact"

  done
done

echo ""
echo "============================================"
echo " EXPERIMENT 1 (emulator) COMPLETE"
echo " Results: $RESULTS"
cat $RESULTS
echo " End: $(date)"
echo "============================================"
