#!/bin/bash
# Submit EuroEval 18 (run_euroeval.sh) for all fine-tuned models and the base models, one job per model and language.
# Usage: bash sft/submit_euroeval_all.sh [model family: prelude|apertus|all] [languages]   (from the scripts directory)
#   bash sft/submit_euroeval_all.sh prelude
#   bash sft/submit_euroeval_all.sh all "sv is"
# Apertus 1.5 runs from the text-only conversion (exp/apertus_text_only.py, final-text), as in the EuroEval 15 runs.
# Languages EuroEval has no datasets for finish in under a minute without results.
M=/proj/dl4nlp/users/x_jenku/magpie/models
S=/proj/dl4nlp/users/x_jenku/magpie/scripts/run_euroeval.sh
FAMILIES=${1:-all}
LANGS=${2:-"da sv no is fo de nl fr it es pt fi pl et lv lt cs sk uk bg el ro hu"}
[ "$FAMILIES" = all ] && FAMILIES="prelude apertus"
mkdir -p /proj/dl4nlp/users/x_jenku/magpie/logs
[ -n "${HF_TOKEN:-}" ] || echo "WARNING: HF_TOKEN is not set in this shell; the jobs inherit it from here."

submit() {   # <checkpoint> <name>
    for lang in $LANGS; do
        sbatch -J "ee_${lang}_$2" "$S" "$1" "$lang"
    done
}
for model in $FAMILIES; do
    ckpt=final; [ "$model" = apertus ] && ckpt=final-text
    for mix in translated localized native mixed; do
        if [ -f "$M/${model}-${mix}/${ckpt}/config.json" ]; then
            submit "$M/${model}-${mix}/${ckpt}" "${model}-${mix}"
        else
            echo "skipping ${model}-${mix}: no ${ckpt} checkpoint"
        fi
    done
    case $model in
        prelude) submit openeurollm/prelude-base prelude-base ;;
        apertus) submit "$M/apertus-base-text" apertus-base ;;
    esac
done
