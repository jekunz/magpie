#!/bin/bash
# Submit run_trnat.sh for every language prepared by `python ../exp/make_trnat.py prepare`, or for the given codes.
# Usage: bash run_trnat_all.sh [lang ...]     (from the scripts directory)
cd /proj/dl4nlp/users/x_jenku/magpie/scripts
langs=("$@")
[ ${#langs[@]} -eq 0 ] && langs=($(ls ../data/trnat))
for lang in "${langs[@]}"; do
    sbatch -J "trnat_${lang}" -o "../data/trnat/${lang}/slurm_%j.out" run_trnat.sh "$lang"
done
