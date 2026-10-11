#!/bin/bash
#SBATCH --job-name=kqd_e1_opt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=debug
#SBATCH --exclude=node5
#SBATCH --output=kqd_e1_opt_%j.out
#SBATCH --error=kqd_e1_opt_%j.err

# Experiment 1, optional third curve: the optimised emulator of the Polaris
# runs (../../Polaris_HiPC/linebyline_polaris.cu, unchanged) rebuilt for the
# A5000 (sm_86) and run on one GPU with K = 4, so the A5000 comparison also
# shows what the optimisations of Sec. IV-H give. Same sweep and repeats as
# run.sh. Its in-program timer brackets the same compute region and prints
# "Wall time: ... ms". Submit from this folder:  sbatch run_optimised.sh

export PATH=/usr/lib64/openmpi/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=/usr/include/openmpi-x86_64

SRCDIR=${SLURM_SUBMIT_DIR:-$(pwd)}
SOURCE=$SRCDIR/../../Polaris_HiPC/linebyline_polaris.cu
BINARY=$SRCDIR/kqd_e1_opt
LOGDIR=$SRCDIR/logs_optimised
REPEATS=${REPEATS:-3}
NQ_MIN=${NQ_MIN:-10}
NQ_MAX=${NQ_MAX:-26}

echo "============================================"
echo " Job ID : $SLURM_JOB_ID"
echo " Nodes  : $SLURM_NODELIST"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Start  : $(date)"
echo "============================================"

cd $SRCDIR
mkdir -p $LOGDIR

# Each script runs in its own working folder, so the three Experiment 1 jobs
# can be submitted together without overwriting each other's input.txt.
WORK=$SRCDIR/work_optimised
mkdir -p $WORK

MPI_COMPILE=$(mpicxx --showme:compile | tr ' ' '\n' | grep -v '^-pthread$' | xargs)
MPI_LINK=$(mpicxx --showme:link \
    | tr ' ' '\n' \
    | grep -v '^-pthread$' \
    | sed 's/^-Wl,\(.*\)/-Xlinker \1/' \
    | xargs)

echo "[build] Compiling linebyline_polaris.cu for sm_86 (COARSEN=1)..."
nvcc -std=c++17 -O3 -arch=sm_86 -DCOARSEN=1 \
     -Xcompiler "-fopenmp,-pthread" \
     $MPI_COMPILE $MPI_LINK \
     ${SOURCE} -o ${BINARY} \
  && echo "[build] OK" \
  || { echo "[build] FAILED"; exit 1; }

RESULTS=$SRCDIR/e1_optimised_1gpu.csv
echo "nQ,rep,JX,JY,JZ,K,E0_kqd,compute_ms" > $RESULTS

JX=0.5; JY=0.5; JZ=0.5; K=4

cd $WORK

for nQ in $(seq $NQ_MIN $NQ_MAX); do
  for rep in $(seq 1 $REPEATS); do

    echo ""
    echo "-----------------------------------------"
    echo " nQ=$nQ  rep=$rep  J=$JX  K=$K"
    echo "-----------------------------------------"

    echo "$JX $JY $JZ $nQ $K" > $WORK/input.txt
    LOG=$LOGDIR/optimised_nQ${nQ}_rep${rep}.log
    export RESULTS_FILE=$LOGDIR/results_nQ${nQ}_rep${rep}.txt
    rm -f $RESULTS_FILE

    ${BINARY} | tee $LOG        # one rank, no srun step needed

    COMPUTE_MS=$(grep "Wall time:" $LOG | head -1 | awk '{print $3}')
    E0_kqd=$(grep -E "^ *K=$K +E0=" $LOG | tail -1 | sed 's/.*E0=//' | awk '{print $1}')
    # This code skips a Krylov dimension it judges unstable and then prints its
    # choice on a "Selected stable ground-state estimate" line instead.
    [ -z "$E0_kqd" ] && E0_kqd=$(grep "Selected stable ground-state estimate" $LOG | tail -1 | sed 's/.*E0=//' | awk '{print $1}')

    echo "$nQ,$rep,$JX,$JY,$JZ,$K,$E0_kqd,$COMPUTE_MS" >> $RESULTS
    echo " compute time: ${COMPUTE_MS} ms   E0_kqd=$E0_kqd"

  done
done

echo ""
echo "============================================"
echo " EXPERIMENT 1 (optimised emulator) COMPLETE"
echo " Results: $RESULTS"
cat $RESULTS
echo " End: $(date)"
echo "============================================"
