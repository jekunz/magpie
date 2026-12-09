#!/bin/bash
#SBATCH -A berzelius-2026-268
#SBATCH -C "fat"
#SBATCH -t 0-12:00:00
#SBATCH --job-name=tag_tasks
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH -o /proj/dl4nlp/users/x_jenku/magpie/logs/tag_tasks_%x_%j.out

# Tags for all instructions of the SFT sets (exp/tag_tasks.py), then the distribution per set.
# Usage: sbatch run_tag_tasks.sh [category|topic]   (default category; Magpie's task categories or open English topics)
# Safe to resubmit: tagging continues where it stopped.

module load Mambaforge/23.3.1-1-hpc1-bdist
conda activate /proj/dl4nlp/users/x_jenku/magpie/magpie

export HF_HOME="/proj/dl4nlp/users/x_jenku/.huggingface_cache"
export HF_HUB_OFFLINE=1
# See run_magpie_basic.sh: no working C compiler on the nodes.
export TORCHDYNAMO_SUPPRESS_ERRORS=1

cd /proj/dl4nlp/users/x_jenku/magpie/scripts
mission=${1:-category}
python ../exp/tag_tasks.py tag --mission "$mission" --enforce_eager && python ../exp/tag_tasks.py summary --mission "$mission"
