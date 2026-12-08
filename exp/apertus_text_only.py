"""Convert an Apertus 1.5 checkpoint (multimodal, model type apertus1p5, transformers 5 fork) into a text-only
ApertusForCausalLM checkpoint (model type apertus), which transformers >= 4.56 and vLLM can load, e.g. for EuroEval.

For text input, Apertus1p5ForConditionalGeneration is exactly embed_tokens -> ApertusModel -> lm_head, so the
conversion only drops the frozen image/audio tokenizers, renames model.language_model.* to model.*, and cuts the
input embeddings to the output_vocab_size (131072) text tokens that the LM head predicts (the rows above are image and
audio codes). The config is rewritten in the transformers 4 format (rope_theta/rope_scaling instead of
rope_parameters). Tokenizer files are copied as they are: run exp/compat_tokenizer.py on fine-tuned checkpoints first.

Usage: python exp/apertus_text_only.py <checkpoint dir or HF repo> <output dir>
  python exp/apertus_text_only.py models/apertus-native/final models/apertus-native/final-text
  python exp/apertus_text_only.py swiss-ai/Apertus-v1.5-8B-base models/apertus-base-text
"""
import json, shutil, sys
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]

def text_config(config):
    tc = dict(config["text_config"])
    vocab = tc.pop("output_vocab_size", None) or tc["vocab_size"]
    rope = dict(tc.pop("rope_parameters"))
    for k in ("model_type", "dtype"):
        tc.pop(k, None)
    return {**tc, "architectures": ["ApertusForCausalLM"], "model_type": "apertus", "vocab_size": vocab,
            "rope_theta": rope.pop("rope_theta"), "rope_scaling": rope, "torch_dtype": "bfloat16",
            "tie_word_embeddings": False}

def convert(src, out):
    src = Path(src) if Path(src).exists() else Path(snapshot_download(
        src, allow_patterns=["*.json", "*.safetensors", "*.jinja"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = text_config(json.load(open(src / "config.json")))
    vocab = config["vocab_size"]
    tok_config = json.load(open(src / "tokenizer_config.json"))
    if "backend" in tok_config:
        sys.exit(f"{src}: tokenizer saved by transformers 5, run exp/compat_tokenizer.py on it first")

    weight_map = {}
    for shard in sorted(src.glob("*.safetensors")):
        tensors = {}
        with safe_open(shard, "pt") as f:
            for k in f.keys():
                if k.startswith("model.language_model."):
                    name = "model." + k[len("model.language_model."):]
                elif k == "lm_head.weight":
                    name = k
                else:
                    continue   # image/audio tokenizers
                t = f.get_tensor(k)
                if name == "model.embed_tokens.weight":
                    t = t[:vocab].clone()
                tensors[name] = t
        if tensors:
            save_file(tensors, out / shard.name, metadata={"format": "pt"})
            weight_map.update({k: shard.name for k in tensors})
    assert weight_map["lm_head.weight"] and weight_map["model.embed_tokens.weight"]
    n_layers = len({k.split(".")[2] for k in weight_map if k.startswith("model.layers.")})
    assert n_layers == config["num_hidden_layers"], (n_layers, config["num_hidden_layers"])
    size = sum((out / s).stat().st_size for s in set(weight_map.values()))
    json.dump({"metadata": {"total_size": size}, "weight_map": dict(sorted(weight_map.items()))},
              open(out / "model.safetensors.index.json", "w"), indent=2)
    json.dump(config, open(out / "config.json", "w"), indent=2)

    gen = json.load(open(src / "generation_config.json"))
    eos = gen.get("eos_token_id")
    gen = {k: v for k, v in gen.items() if k in ("bos_token_id", "pad_token_id", "eos_token_id")}
    if isinstance(eos, list):
        gen["eos_token_id"] = sorted(set(eos))
    json.dump(gen, open(out / "generation_config.json", "w"), indent=2)
    for f in TOKENIZER_FILES + ["sft_args.json"]:
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    print(f"{src} -> {out}: {len(weight_map)} tensors, {n_layers} layers, vocab {vocab}")

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
