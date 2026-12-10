#!/bin/bash
#SBATCH --job-name=kqd_e3
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --partition=debug
#SBATCH --exclude=node5
#SBATCH --output=kqd_e3_%j.out
#SBATCH --error=kqd_e3_%j.err

# Experiment 3, two parts in one allocation of three nodes (one RTX A5000 each):
#   A. cudaMalloc / cudaFree latency against request size (cudamalloc_bench.cu, one GPU),
#      for the 15-qubit step and the large-nQ allocation cost.
#   B. strong scaling at nQ = 23 on 1, 2 and 3 nodes, REPEATS runs each, interleaved:
#      the original emulator (linebyline.cu, the build of the three-node figure) and the
#      optimised emulator (linebyline_polaris.cu) with coarsening factor C = 1, 2, 4.
# Settings as in the paper: J = 0.5, K = 4, n_T = 4.
# Everything this job needs is in this folder. Submit from here:  sbatch run.sh
# Results: e3_malloc.csv, e3_scaling.csv (one row per run), logs in logs_e3/.

export PATH=/usr/lib64/openmpi/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=/usr/include/openmpi-x86_64

SRCDIR=${SLURM_SUBMIT_DIR:-$(pwd)}
cd $SRCDIR
source $SRCDIR/params.txt      # inputs: edit params.txt in this folder
LOGDIR=$SRCDIR/logs_e3; mkdir -p $LOGDIR

echo "============================================"
echo " Job ID : $SLURM_JOB_ID   Nodes: $SLURM_JOB_NODELIST"
echo " GPU    : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Driver : $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
echo " nvcc   : $(nvcc --version | tail -1)"
echo " Start  : $(date)"
echo "============================================"

# ---- build ----
MPI_COMPILE=$(mpicxx --showme:compile | tr ' ' '\n' | grep -v '^-pthread$' | xargs)
MPI_LINK=$(mpicxx --showme:link | tr ' ' '\n' | grep -v '^-pthread$' \
           | sed 's/^-Wl,\(.*\)/-Xlinker \1/' | xargs)
nvcc -std=c++17 -O2 -arch=sm_86 cudamalloc_bench.cu -o e3_bench || { echo "[build] bench FAILED"; exit 1; }
nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler "-fopenmp,-pthread" $MPI_COMPILE $MPI_LINK \
     linebyline.cu -o e3_orig || { echo "[build] original FAILED"; exit 1; }
for C in 1 2 4; do
  nvcc -std=c++17 -O3 -arch=sm_86 -DCOARSEN=$C -Xcompiler "-fopenmp,-pthread" $MPI_COMPILE $MPI_LINK \
       linebyline_polaris.cu -o e3_opt_c$C || { echo "[build] optimised C=$C FAILED"; exit 1; }
done
echo "[build] OK"

# ---- A. allocation latency, one GPU ----
echo "[A] cudaMalloc benchmark"
srun -N1 -n1 $SRCDIR/e3_bench 10 28 21 > $SRCDIR/e3_malloc.csv 2> $LOGDIR/malloc.log
cat $LOGDIR/malloc.log

# ---- B. strong scaling at nQ = 23 ----
RES=$SRCDIR/e3_scaling.csv
echo "code,C,ranks,rep,nQ,E0_kqd,compute_ms" > $RES
WORK=$SRCDIR/work_e3; mkdir -p $WORK
cd $WORK
for rep in $(seq 1 $REPEATS); do
  for R in 1 2 3; do
    LAUNCH="srun --mpi=pmix -N $R -n $R --ntasks-per-node=1"

    # original emulator (no coarsening switch, C = 1)
    echo "$JX $JY $JZ $NQ $K $NT" > input.txt
    LOG=$LOGDIR/orig_R${R}_rep${rep}.log
    $LAUNCH $SRCDIR/e3_orig > $LOG 2>&1
    MS=$(grep "^TOTAL" $LOG | sed 's/.*ms=//')
    E0=$(grep "K=$K " qkd_results.txt 2>/dev/null | tail -1 | awk '{print $2}' | sed 's/E0=//')
    echo "original,1,$R,$rep,$NQ,$E0,$MS" >> $RES
    echo " rep=$rep R=$R original      : $MS ms"

    # optimised emulator, C = 1, 2, 4
    for C in 1 2 4; do
      echo "$JX $JY $JZ $NQ $K" > input.txt
      LOG=$LOGDIR/opt_c${C}_R${R}_rep${rep}.log
      export RESULTS_FILE=$LOGDIR/opt_results_c${C}_R${R}_rep${rep}.txt
      $LAUNCH $SRCDIR/e3_opt_c$C > $LOG 2>&1
      MS=$(grep "Wall time:" $LOG | head -1 | awk '{print $3}')
      E0=$(grep -E "^ *K=$K +E0=" $LOG | tail -1 | sed 's/.*E0=//' | awk '{print $1}')
      echo "optimised,$C,$R,$rep,$NQ,$E0,$MS" >> $RES
      echo " rep=$rep R=$R optimised C=$C : $MS ms"
    done
  done
done

echo ""
echo "============================================"
echo " DONE $(date)"
echo "== e3_malloc.csv";  cat $SRCDIR/e3_malloc.csv
echo "== e3_scaling.csv"; cat $RES
echo "============================================"
