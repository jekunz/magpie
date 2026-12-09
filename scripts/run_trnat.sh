#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -C "fat"
#SBATCH -t 0-10:00:00
#SBATCH --job-name=trnat
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1

# Native responses to the translated instructions of one language, for the trnat SFT set (exp/make_trnat.py).
# The gen_res.py call is the one of run_magpie_basic.sh, so the responses are generated exactly like the native ones.
# Usage: sbatch -J trnat_<lang> run_trnat.sh <lang>      (after: python ../exp/make_trnat.py prepare)
#   bash run_trnat_all.sh                                  # all languages
# Safe to resubmit: gen_res.py resumes from its checkpoint file.

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/magpie/magpie

export HF_HOME="/proj/dl4nlp/users/x_jenku/.huggingface_cache"

lang=$1
model_path="google/gemma-3-27b-it"
n=1000   # batch size, as in run_magpie_basic.sh
device="0"

# See run_magpie_basic.sh: no working C compiler on the nodes.
export TORCHDYNAMO_SUPPRESS_ERRORS=1

# sbatch runs a copy of this script from a spool directory, so hardcode the repo path (gen_res.py reads
# ../configs/model_configs.json relative to scripts/).
cd /proj/dl4nlp/users/x_jenku/magpie/scripts

ins_file="../data/trnat/${lang}/trnat_${lang}_ins.json"
[ -f "$ins_file" ] || { echo "missing $ins_file: run python ../exp/make_trnat.py prepare first"; exit 1; }
if [ -f "${ins_file%.json}_res.json" ]; then
    echo "[run_trnat] ${ins_file%.json}_res.json exists, nothing to do"
    exit 0
fi

echo "[run_trnat] Generating responses for $ins_file"
CUDA_VISIBLE_DEVICES=$device python ../exp/gen_res.py \
    --device $device \
    --model_path "$model_path" \
    --batch_size $n \
    --top_p 1 \
    --temperature 0.7 \
    --repetition_penalty 1 \
    --tensor_parallel_size 1 \
    --gpu_memory_utilization 0.9 \
    --enforce_eager \
    --checkpoint_every 1 \
    --input_file "$ins_file" \
    --offline

echo "[run_trnat] Done. Output: ${ins_file%.json}_res.json"
