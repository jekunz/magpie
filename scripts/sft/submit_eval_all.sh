#!/bin/bash
# Submit the evaluation of all fine-tuned models (MultiBLiMP + FLORES+) and of the base models (MultiBLiMP only: they
# have no chat template, so zero-shot translation prompts do not apply).
# Usage: bash sft/submit_eval_all.sh     (from the scripts directory, after the fine-tuning runs have finished)
M=/proj/dl4nlp/users/x_jenku/magpie/models
S=/proj/dl4nlp/users/x_jenku/magpie/scripts/run_eval.sh
mkdir -p /proj/dl4nlp/users/x_jenku/magpie/logs
for model in prelude apertus; do
    for mix in translated localized native mixed; do
        if [ -f "$M/${model}-${mix}/final/config.json" ]; then
            sbatch -J "eval_${model}-${mix}" "$S" "$M/${model}-${mix}/final" "${model}-${mix}"
        else
            echo "skipping ${model}-${mix}: no final checkpoint"
        fi
    done
done
sbatch -J eval_prelude-base "$S" openeurollm/prelude-base prelude-base --tasks multiblimp
sbatch -J eval_apertus-base "$S" swiss-ai/Apertus-v1.5-8B-base apertus-base --tasks multiblimp
