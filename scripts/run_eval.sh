#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J eval
#SBATCH -C "fat"
#SBATCH --gpus 8
#SBATCH -t 0-05:00:00
#SBATCH -o /proj/dl4nlp/users/x_jenku/magpie/logs/eval_%x_%j.out

# Evaluate one model on MultiBLiMP and FLORES+ (exp/evaluate.py), one node with 8 GPUs.
# Usage: sbatch -J eval_<name> run_eval.sh <checkpoint dir or HF repo> <name> [evaluate.py arguments]
#   sbatch -J eval_prelude-native run_eval.sh /proj/dl4nlp/users/x_jenku/magpie/models/prelude-native/final prelude-native
#   bash sft/submit_eval_all.sh        # all fine-tuned models + base models (MultiBLiMP only)
# Outputs go to magpie/eval_results/<name>/. Safe to resubmit: finished languages are skipped.
# Scores: python exp/eval_summary.py eval_results

model=$1
name=$2
shift 2

ENV=/proj/dl4nlp/users/x_jenku/envs/sft
# Triton compiles small C helpers with gcc at runtime; NSC's gcc only works with a build environment loaded.
module load buildenv-gcccuda/12.1.1-gcc12.3.0
module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate "$ENV"
export PATH="$ENV/bin:$PATH"

export HF_HOME="/proj/dl4nlp/users/x_jenku/.huggingface_cache"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /proj/dl4nlp/users/x_jenku/magpie

"$ENV/bin/python" -m torch.distributed.run --standalone --nproc_per_node 8 exp/evaluate.py \
    --model "$model" --out "/proj/dl4nlp/users/x_jenku/magpie/eval_results/${name}" "$@"
