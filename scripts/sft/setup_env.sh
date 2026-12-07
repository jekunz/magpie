#!/bin/bash
# One-time setup of the fine-tuning environment on Berzelius (login node is fine, takes ~15 min).
# Usage: bash sft/setup_env.sh
#
# Apertus 1.5 needs the swiss-ai fork of transformers (its model card pins this commit); the fork also covers Prelude
# (Qwen3 architecture). It is installed after TRL so that its pinned dependencies (e.g. huggingface-hub) win.
# Needs a Hugging Face token in $HF_HOME (huggingface-cli login) with access to the gated Apertus base model and the
# private data repo jekunz/magpie-multilingual-ift-mixes.
set -e
ENV=/proj/dl4nlp/users/x_jenku/envs/sft
TRANSFORMERS="git+https://github.com/swiss-ai/transformers.git@0c5e12f18a5ff5c93cb1ef755aebbd557e26e884"

module load Mambaforge/23.3.1-1-hpc1-bdist
conda create -y -p "$ENV" python=3.11
conda activate "$ENV"

pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install trl==1.19.0 deepspeed accelerate datasets safetensors sentencepiece wandb sacrebleu
pip install "transformers @ $TRANSFORMERS"
pip check

python - <<'EOF'
import torch, transformers, trl, deepspeed
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from transformers.models.apertus1p5 import Apertus1p5ForConditionalGeneration
from transformers.models.qwen3 import Qwen3ForCausalLM
print("torch", torch.__version__, "transformers", transformers.__version__, "trl", trl.__version__,
      "deepspeed", deepspeed.__version__)
for repo in ["openeurollm/prelude-base", "swiss-ai/Apertus-v1.5-8B-base"]:
    AutoTokenizer.from_pretrained(repo)
print("ok")
EOF
