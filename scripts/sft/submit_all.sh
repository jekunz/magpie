#!/bin/bash
# Submit all fine-tuning runs: 2 models x 4 mixes.
# Usage: bash sft/submit_all.sh [sft.py arguments]     (from the scripts directory)
mkdir -p /proj/dl4nlp/users/x_jenku/magpie/logs
for model in prelude apertus; do
    for mix in translated localized native mixed; do
        sbatch -J "sft_${model}_${mix}" /proj/dl4nlp/users/x_jenku/magpie/scripts/run_sft.sh "$model" "$mix" "$@"
    done
done
