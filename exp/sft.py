"""Full fine-tuning of a base model on one of the multilingual SFT mixes (jekunz/magpie-multilingual-ift-mixes).

Models:
  prelude   openeurollm/prelude-base          (Qwen3 architecture, Gemma-style tokenizer)
  apertus   swiss-ai/Apertus-v1.5-8B-base     (multimodal; only the language model is trained, needs the swiss-ai
                                               transformers fork, see scripts/sft/setup_env.sh)
Neither base model has a chat template, so each gets a minimal one built from its own turn tokens (no system prompt),
and the loss is computed on the assistant turn only.

Hyperparameters follow the Magpie SFT recipes (recipes/Llama-3.1-8B-Magpie-Align-SFT-v0.1): lr 2e-5, cosine schedule,
10% warmup, 2 epochs, no weight decay; global batch 128 sequences, max. 4096 tokens.

Usage (one node, 8 GPUs; see scripts/run_sft.sh):
  torchrun --nproc_per_node 8 exp/sft.py --model prelude --mix localized --output_dir models/prelude-localized
Resumes from the last checkpoint in output_dir.
"""
import argparse, json, shutil
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

DATA = "jekunz/magpie-multilingual-ift-mixes"
MIXES = ["translated", "localized", "native", "mixed"]

PRELUDE_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'user' %}<start_of_turn>user\n{{ m['content'] }}<end_of_turn>\n"
    "{% elif m['role'] == 'assistant' %}<start_of_turn>model\n{{ m['content'] }}<end_of_turn>\n{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
APERTUS_TEMPLATE = (   # the turn tokens of the Apertus 1.5 instruct template, without its system and developer blocks
    "{{ bos_token }}{% for m in messages %}"
    "{% if m['role'] == 'user' %}<|user_start|>{{ m['content'] }}<|user_end|>"
    "{% elif m['role'] == 'assistant' %}<|assistant_start|>{{ m['content'] }}<|assistant_end|>{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}<|assistant_start|>{% endif %}")

MODELS = {
    "prelude": {"repo": "openeurollm/prelude-base", "template": PRELUDE_TEMPLATE, "end_of_turn": "<end_of_turn>"},
    "apertus": {"repo": "swiss-ai/Apertus-v1.5-8B-base", "template": APERTUS_TEMPLATE, "end_of_turn": "<|assistant_end|>"},
}
APERTUS_FROZEN = ("vision_tokenizer", "audio_tokenizer")   # image/audio encoders, unused for text

def load_model(name, repo, attn):
    if name == "apertus":
        from transformers import AutoModelForMultimodalLM
        attn = {"text_config": attn, "vision_config": "eager", "audio_config": "eager"}   # encoders: eager only
        model = AutoModelForMultimodalLM.from_pretrained(repo, dtype=torch.bfloat16, attn_implementation=attn)
        for n, p in model.named_parameters():
            if any(f in n for f in APERTUS_FROZEN):
                p.requires_grad = False
    else:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, attn_implementation=attn)
    return model

def fetch(repo, filename):
    return str(Path(repo) / filename) if Path(repo).is_dir() else hf_hub_download(repo, filename)

def restore_apertus_encoders(repo, out_dir):
    '''DeepSpeed casts the whole model to bf16, including the frozen fp32 image/audio encoders. They were not trained,
    so put the original fp32 weights back into the saved checkpoint, and copy the processor config.'''
    index = json.load(open(fetch(repo, "model.safetensors.index.json")))["weight_map"]
    original = {}
    for f in {f for k, f in index.items() if any(p in k for p in APERTUS_FROZEN)}:
        original.update(load_file(fetch(repo, f)))
    replaced = 0
    for shard in sorted(Path(out_dir).glob("*.safetensors")):
        tensors = load_file(shard)
        hit = [k for k in tensors if k in original]
        if hit:
            tensors.update({k: original[k] for k in hit})
            save_file(tensors, shard, metadata={"format": "pt"})
            replaced += len(hit)
    print(f"restored {replaced} of {len(original)} original image/audio encoder tensors")
    assert replaced == len(original), "saved checkpoint does not contain all encoder weights under the original names"
    shutil.copy(fetch(repo, "processor_config.json"), Path(out_dir) / "processor_config.json")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--mix", choices=MIXES, required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--deepspeed", default=str(Path(__file__).parent.parent / "configs" / "ds_zero2.json"))
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--global_batch", type=int, default=128)
    ap.add_argument("--per_device_batch", type=int, default=2)
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--attn", default="sdpa", help="sdpa or flash_attention_2 (needs flash-attn)")
    ap.add_argument("--report_to", default="none", help="e.g. wandb")
    ap.add_argument("--max_steps", type=int, default=-1, help="for test runs")
    args = ap.parse_args()
    spec = MODELS[args.model]

    world = int(__import__("os").environ.get("WORLD_SIZE", 1))
    accum = args.global_batch // (args.per_device_batch * world)
    assert accum * args.per_device_batch * world == args.global_batch, "global batch not divisible"

    tokenizer = AutoTokenizer.from_pretrained(spec["repo"])
    tokenizer.chat_template = spec["template"]
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # prompt-completion format: TRL computes the loss on the completion (assistant turn) only
    ds = load_dataset(DATA, args.mix, split="train")
    ds = ds.map(lambda r: {"prompt": [r["messages"][0]], "completion": [r["messages"][1]]},
                remove_columns=ds.column_names)

    model = load_model(args.model, spec["repo"], args.attn)
    eot = tokenizer.convert_tokens_to_ids(spec["end_of_turn"])
    eos = model.generation_config.eos_token_id if args.model == "apertus" else []   # Prelude's has Qwen's ids
    eos = [e for e in (eos if isinstance(eos, list) else [eos]) if e is not None]
    model.generation_config.eos_token_id = sorted({eot, tokenizer.eos_token_id, *eos})   # stop at end of turn
    model.generation_config.bos_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,   # fraction of all steps
        weight_decay=0.0,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=accum,
        max_length=args.max_length,
        completion_only_loss=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        deepspeed=args.deepspeed or None,
        logging_steps=10,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=1,
        report_to=args.report_to,
        run_name=Path(args.output_dir).name,
        seed=42,
        dataloader_num_workers=4,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=ds, processing_class=tokenizer)

    last = get_last_checkpoint(args.output_dir) if Path(args.output_dir).is_dir() else None
    if last:
        print("resuming from", last)
    trainer.train(resume_from_checkpoint=last)

    final = Path(args.output_dir) / "final"
    trainer.save_model(str(final))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(final)
        model.generation_config.save_pretrained(final)
        if args.model == "apertus":
            restore_apertus_encoders(spec["repo"], final)
        json.dump(vars(args), open(final / "sft_args.json", "w"), indent=1)
        for ckpt in Path(args.output_dir).glob("checkpoint-*"):   # optimizer states are ~100 GB per checkpoint
            shutil.rmtree(ckpt)
        print("saved", final)

if __name__ == "__main__":
    main()
