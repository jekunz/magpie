#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -J euroeval
#SBATCH -C "fat"
#SBATCH --gpus 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 256G
#SBATCH -t 0-03:00:00
#SBATCH -o /proj/dl4nlp/users/x_jenku/magpie/logs/euroeval_%x_%j.out
#SBATCH --signal=TERM@90

# Run EuroEval 18 (container euroeval-new2.sif: transformers 5.15, vLLM 0.27) on one model and language.
# Usage: sbatch -J ee_<lang>_<name> run_euroeval.sh <checkpoint dir or HF repo> <language>
#   sbatch -J ee_sv_prelude-native run_euroeval.sh /proj/dl4nlp/users/x_jenku/magpie/models/prelude-native/final sv
#   bash sft/submit_euroeval_all.sh     # all models and languages
# Results are appended to magpie/eval_results/euroeval/euroeval_benchmark_results.jsonl, separate from the
# EuroEval 15 results (other datasets, other record format). Safe to resubmit: finished datasets are skipped.
# HF_TOKEN is taken from the environment at submission (sbatch exports it); it is not stored here.
# Plots: python exp/plot_euroeval.py eval_results/euroeval/euroeval_benchmark_results.jsonl paper/figures

set -euo pipefail

model=$1
language=$2

SIF=/proj/dl4nlp/users/x_jenku/euroeval/euroeval-new2.sif
EUROEVAL_BIN=/opt/conda/envs/ee312/bin/euroeval   # not on PATH inside this container
RESULTS_DIR=/proj/dl4nlp/users/x_jenku/magpie/eval_results/euroeval
# Per-job cache: jobs sharing one cache deleted each other's model-output files and raced on dataset downloads.
CACHE_DIR=/proj/dl4nlp/users/x_jenku/euroeval/.euroeval_cache/job_${SLURM_JOB_ID}
export HF_HOME=/proj/dl4nlp/users/x_jenku/.huggingface_cache
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.8"

[ -n "${HF_TOKEN:-}" ] || echo "WARNING: HF_TOKEN is not set; gated datasets or models may fail."
mkdir -p "$RESULTS_DIR" "$CACHE_DIR"
trap 'rm -rf "$CACHE_DIR"' EXIT
cd "$RESULTS_DIR"
echo "model $model, language $language, node $SLURMD_NODENAME, start $(date)"

apptainer exec --nv --pwd "$RESULTS_DIR" \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    --env HF_HOME="$HF_HOME" \
    --env HF_DATASETS_CACHE="$CACHE_DIR/datasets" \
    --env EUROEVAL_CACHE_DIR="$CACHE_DIR" \
    --env PYTORCH_ALLOC_CONF="$PYTORCH_ALLOC_CONF" \
    --env HF_HUB_DISABLE_XET=1 \
    "$SIF" "$EUROEVAL_BIN" \
        --model "$model" \
        --language "$language" \
        --cache-dir "$CACHE_DIR" \
        --evaluate-val-split \
        --trust-remote-code \
        --save-results \
        --verbose

echo "done $(date)"
