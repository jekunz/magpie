"""Evaluate a (fine-tuned or base) model on MultiBLiMP and FLORES+ translation. Writes raw outputs only; scores are
computed by exp/eval_summary.py.

MultiBLiMP (jumelet/multiblimp): grammaticality minimal pairs. As in the official evaluation (jumelet/multiblimp,
src/lm_eval/score.py), each sentence is scored by its summed log-probability, and a pair counts as correct if the
grammatical sentence is more probable (delta = NLL(wrong) - NLL(correct) > 0). The per-token mean is saved as well.
Unlike the official minicons setup, which does not score the first token, a BOS token is prepended so that every token
of the sentence is scored (some pairs differ in the first word).
  -> <out>/multiblimp/<lang>.tsv

FLORES+ (openlanguagedata/flores_plus, devtest, 1012 sentences): zero-shot translation English -> language and
language -> English with the model's chat template, greedy decoding. The first non-empty line of the answer is the
translation. Two prompt setups: the instruction in English ("en") or in the non-English language of the pair
("native", exp/flores_prompts.py); the instruction says the same in both.
  -> <out>/flores/<setup>/<src>-<tgt>.jsonl

Usage (one process per GPU; the tasks are split across processes, finished tasks are skipped):
  torchrun --nproc_per_node 8 exp/evaluate.py --model models/prelude-native/final --out eval_results/prelude-native
  torchrun --nproc_per_node 8 exp/evaluate.py --model openeurollm/prelude-base --tasks multiblimp --out ...
"""
import argparse, json, os
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from flores_prompts import PROMPTS

# code: (name, FLORES+ code, MultiBLiMP code). MultiBLiMP has no Norwegian, Luxembourgish or Maltese, and one
# Serbo-Croatian set (hbs), evaluated under hr. FLORES+ has no Montenegrin.
LANGS = {
    "en": ("English", "eng_Latn", "eng"), "de": ("German", "deu_Latn", "deu"), "fr": ("French", "fra_Latn", "fra"),
    "es": ("Spanish", "spa_Latn", "spa"), "it": ("Italian", "ita_Latn", "ita"), "pt": ("Portuguese", "por_Latn", "por"),
    "ru": ("Russian", "rus_Cyrl", "rus"), "pl": ("Polish", "pol_Latn", "pol"), "nl": ("Dutch", "nld_Latn", "nld"),
    "sv": ("Swedish", "swe_Latn", "swe"), "da": ("Danish", "dan_Latn", "dan"),
    "nb": ("Norwegian Bokmål", "nob_Latn", None), "cs": ("Czech", "ces_Latn", "ces"),
    "ro": ("Romanian", "ron_Latn", "ron"), "uk": ("Ukrainian", "ukr_Cyrl", "ukr"), "hu": ("Hungarian", "hun_Latn", "hun"),
    "fi": ("Finnish", "fin_Latn", "fin"), "bg": ("Bulgarian", "bul_Cyrl", "bul"), "ca": ("Catalan", "cat_Latn", "cat"),
    "hr": ("Croatian", "hrv_Latn", "hbs"), "sk": ("Slovak", "slk_Latn", "slk"), "sr": ("Serbian", "srp_Cyrl", None),
    "sl": ("Slovenian", "slv_Latn", "slv"), "et": ("Estonian", "ekk_Latn", "est"), "be": ("Belarusian", "bel_Cyrl", "bel"),
    "mk": ("Macedonian", "mkd_Cyrl", "mkd"), "gl": ("Galician", "glg_Latn", "glg"), "is": ("Icelandic", "isl_Latn", "isl"),
    "fo": ("Faroese", "fao_Latn", "fao"), "lb": ("Luxembourgish", "ltz_Latn", None), "tr": ("Turkish", "tur_Latn", "tur"),
    "el": ("Greek", "ell_Grek", "ell"), "lt": ("Lithuanian", "lit_Latn", "lit"), "bs": ("Bosnian", "bos_Latn", None),
    "lv": ("Latvian", "lvs_Latn", "lav"), "sq": ("Albanian", "als_Latn", "sqi"), "ga": ("Irish", "gle_Latn", "gle"),
    "mt": ("Maltese", "mlt_Latn", None), "cnr": ("Montenegrin", None, None),
}
PROMPT = "Translate the following text from {src} into {tgt}. Reply with the translation only."

def instruction(src, tgt, setup):
    if setup == "en":
        return PROMPT.format(src=LANGS[src][0], tgt=LANGS[tgt][0])
    return PROMPTS[tgt]["to"] if src == "en" else PROMPTS[src]["from"]

def load_model(path, device):
    kind = AutoConfig.from_pretrained(path).model_type
    if kind == "apertus1p5":   # multimodal checkpoint; the image/audio encoders only support eager attention
        from transformers import AutoModelForMultimodalLM
        model = AutoModelForMultimodalLM.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation={"text_config": "sdpa", "vision_config": "eager",
                                                             "audio_config": "eager"})
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    return model.to(device).eval()

@torch.no_grad()
def sentence_logprobs(model, tok, sents, batch_size):
    '''Summed log-probability and number of scored tokens per sentence, with BOS prepended.'''
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ids = [bos + tok(s, add_special_tokens=False)["input_ids"] for s in sents]
    out = [None] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        n = max(len(ids[i]) for i in idx)
        x = torch.full((len(idx), n), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(idx), n), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            mask[r, :len(ids[i])] = 1
        x, mask = x.to(model.device), mask.to(model.device)
        logits = model(input_ids=x, attention_mask=mask).logits[:, :-1]
        # one row at a time in fp32: a full fp32 log-softmax over Prelude's 262k vocabulary runs out of memory
        lp = torch.stack([torch.log_softmax(logits[r].float(), -1).gather(-1, x[r, 1:, None])[..., 0]
                          for r in range(len(idx))]) * mask[:, 1:]
        del logits
        for r, i in enumerate(idx):
            out[i] = (lp[r].sum().item(), int(mask[r, 1:].sum()))
    return out

def run_multiblimp(model, tok, lang, path, args):
    df = pd.read_csv(hf_hub_download("jumelet/multiblimp", f"{LANGS[lang][2]}/data.tsv", repo_type="dataset"),
                     sep="\t")
    if args.limit:
        df = df.head(args.limit)
    good = sentence_logprobs(model, tok, df["sen"].tolist(), args.batch_size)
    bad = sentence_logprobs(model, tok, df["wrong_sen"].tolist(), args.batch_size)
    out = df[["sen", "wrong_sen", "phenomenon", "grammatical_feature", "ungrammatical_feature"]].copy()
    out["sen_nll"] = [-s for s, _ in good]
    out["wrong_nll"] = [-s for s, _ in bad]
    out["sen_tokens"] = [n for _, n in good]
    out["wrong_tokens"] = [n for _, n in bad]
    out["delta"] = out["wrong_nll"] - out["sen_nll"]
    out["delta_mean"] = out["wrong_nll"] / out["wrong_tokens"] - out["sen_nll"] / out["sen_tokens"]
    out.to_csv(path, sep="\t", index=False)

def flores(code, limit):
    d = load_dataset("openlanguagedata/flores_plus", code, split="devtest").sort("id")
    return d["text"][:limit] if limit else d["text"]

@torch.no_grad()
def run_flores(model, tok, src, tgt, setup, path, args):
    sources, refs = flores(LANGS[src][1], args.limit), flores(LANGS[tgt][1], args.limit)
    head = instruction(src, tgt, setup)
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"{head}\n\n{t}"}],
                                       tokenize=False, add_generation_prompt=True) for t in sources]
    hyps = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    tok.padding_side = "left"
    for k in range(0, len(order), args.batch_size):
        idx = order[k:k + args.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        for r, i in enumerate(idx):
            raw = tok.decode(gen[r, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            hyps[i] = {"raw": raw, "hyp": next((l.strip() for l in raw.splitlines() if l.strip()), "")}
    with open(path, "w") as f:
        for i, (s, r, h) in enumerate(zip(sources, refs, hyps)):
            f.write(json.dumps({"id": i, "prompt": head, "src": s, "ref": r, **h}, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint directory or HF repo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["multiblimp", "flores"], choices=["multiblimp", "flores"])
    ap.add_argument("--langs", nargs="+", default=[l for l in LANGS if l != "en"])
    ap.add_argument("--prompts", nargs="+", default=["en", "native"], choices=["en", "native"],
                    help="FLORES+ instruction language: English and/or the non-English language of the pair")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="examples per task, for test runs")
    args = ap.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{os.environ.get('LOCAL_RANK', 0)}" if torch.cuda.is_available() else "cpu"

    out = Path(args.out)
    todo = []
    if "multiblimp" in args.tasks:
        (out / "multiblimp").mkdir(parents=True, exist_ok=True)
        todo += [("multiblimp", l, None, None, out / "multiblimp" / f"{l}.tsv")
                 for l in ["en"] + args.langs if LANGS[l][2]]
    if "flores" in args.tasks:
        for setup in args.prompts:
            (out / "flores" / setup).mkdir(parents=True, exist_ok=True)
            for l in args.langs:
                if LANGS[l][1]:
                    todo += [("flores", "en", l, setup, out / "flores" / setup / f"en-{l}.jsonl"),
                             ("flores", l, "en", setup, out / "flores" / setup / f"{l}-en.jsonl")]
    todo = [t for t in todo[rank::world] if not t[-1].exists()]
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_model(args.model, device)
    for task, a, b, setup, path in todo:
        tmp = path.with_suffix(path.suffix + ".part")
        if task == "multiblimp":
            run_multiblimp(model, tok, a, tmp, args)
        else:
            run_flores(model, tok, a, b, setup, tmp, args)
        tmp.rename(path)
        print(f"[rank {rank}] done {path.name}", flush=True)

if __name__ == "__main__":
    main()
