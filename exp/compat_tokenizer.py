"""Make fine-tuned checkpoints loadable with older transformers versions (e.g. in the EuroEval container).

exp/sft.py saves the tokenizer with transformers 5, whose tokenizer_config.json (tokenizer_class LlamaTokenizer with
backend "tokenizers") older versions cannot load. Fine-tuning only added a chat template, so this copies the base
model's original tokenizer files into the checkpoint and adds the chat template to tokenizer_config.json. The
transformers 5 files are moved to <checkpoint>/tokenizer_v5/. Running it twice is harmless.

Usage: python exp/compat_tokenizer.py models/prelude-*/final models/apertus-*/final
"""
import json, shutil, sys
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

BASE = {"prelude": "openeurollm/prelude-base", "apertus": "swiss-ai/Apertus-v1.5-8B-base"}
TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "tokenizer.model", "vocab.json", "merges.txt"}

def convert(ckpt):
    ckpt = Path(ckpt)
    backup = ckpt / "tokenizer_v5"
    if not backup.exists():
        backup.mkdir()
        for f in TOKENIZER_FILES | {"chat_template.jinja"}:
            if (ckpt / f).exists():
                shutil.move(ckpt / f, backup / f)
    template = (backup / "chat_template.jinja").read_text()
    repo = BASE[json.load(open(ckpt / "sft_args.json"))["model"]]
    for f in sorted(TOKENIZER_FILES & set(list_repo_files(repo))):
        shutil.copy(hf_hub_download(repo, f), ckpt / f)
    config = json.load(open(ckpt / "tokenizer_config.json"))
    config["chat_template"] = template
    json.dump(config, open(ckpt / "tokenizer_config.json", "w"), indent=2, ensure_ascii=False)
    shutil.copy(backup / "chat_template.jinja", ckpt / "chat_template.jinja")
    print(f"{ckpt}: tokenizer files from {repo}")

if __name__ == "__main__":
    for c in sys.argv[1:]:
        convert(c)
