#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J sft
#SBATCH -C "fat"
#SBATCH --gpus 8
#SBATCH -t 1-00:00:00
#SBATCH -o /proj/dl4nlp/users/x_jenku/magpie/logs/sft_%x_%j.out

# Full fine-tuning on one SFT mix, one node with 8 A100 80GB (exp/sft.py).
# Usage: sbatch -J sft_<model>_<mix> run_sft.sh <prelude|apertus> <translated|localized|native|mixed> [sft.py arguments]
#   sbatch -J sft_prelude_native run_sft.sh prelude native
#   bash sft/submit_all.sh             # all 8 runs
# Create the log directory first: mkdir -p /proj/dl4nlp/users/x_jenku/magpie/logs
# Safe to resubmit: training resumes from the last checkpoint in the output directory.

model=$1
mix=$2
shift 2

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/envs/sft

export HF_HOME="/proj/dl4nlp/users/x_jenku/.huggingface_cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

# sbatch copies this script into a spool directory and runs it from there,
# so hardcode the real path (same as run_magpie.sh).
cd /proj/dl4nlp/users/x_jenku/magpie

torchrun --standalone --nproc_per_node 8 exp/sft.py \
    --model "$model" --mix "$mix" \
    --output_dir "/proj/dl4nlp/users/x_jenku/magpie/models/${model}-${mix}" \
    "$@"
