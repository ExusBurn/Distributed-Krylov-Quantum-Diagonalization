#!/bin/bash
#PBS -N kqd_cudaq_scaling
#PBS -l select=1:ncpus=32:ngpus=4
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:eagle
#PBS -q debug
#PBS -A DFTCalculations
#PBS -o /lus/eagle/projects/DFTCalculations/aadithya_1/download/FinalProject_PP_Publication/CUDAQ/kqd_cudaq_2.out
#PBS -e /lus/eagle/projects/DFTCalculations/aadithya_1/download/FinalProject_PP_Publication/CUDAQ/kqd_cudaq_2.err
#PBS -m abe
#PBS -M <your-email>

set -euo pipefail

module purge
module load cuda/12.9

WORK_DIR=/lus/eagle/projects/DFTCalculations/aadithya_1/download/FinalProject_PP_Publication/CUDAQ
cd "$WORK_DIR"
source "$WORK_DIR/cudaq-install/set_env.sh"

# ── Run 1: mqpu version (4 GPUs) ──
nvq++ cudaQ_mgpu.cpp -o kqd_4gpu --target nvidia --target-option mqpu,fp64
./kqd_4gpu
mv kqd_results.txt kqd_results_4gpu.txt

# # ── Run 2: single-GPU version ──
# nvq++ cudaQ.cpp -o kqd_1gpu --target nvidia --target-option fp64
# ./kqd_1gpu
# mv kqd_results.txt kqd_results_1gpu.txt

# # Scaling: nQ = 10..11, one test case per line
# > input.txt
# for nQ in $(seq 10 11); do
#     echo "1.0 1.0 1.0 ${nQ}" >> input.txt
# done

#./kqd_cudaq

echo "============================================================"
echo "Run complete. Results in kqd_results.txt"