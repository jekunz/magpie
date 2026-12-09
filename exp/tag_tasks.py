"""Task-category tags for the instructions of the SFT sets, as in Magpie (exp/unitag.py, mission `classification`).

Every distinct instruction of the sets (the English source included) gets one primary tag and a list of other tags
from Magpie's 12 categories (Information seeking, Reasoning, Planning, Editing, Coding & Debugging, Math, Role playing,
Data analysis, Creative writing, Advice seeking, Brainstorming, Others). The prompt is Magpie's (str_utils.
input_classification), with the instruction in its own language. Magpie tags with Llama-3-8B-Instruct; since most
instructions here are not English, the default tagger is gemma-3-27b-it, the model that generated the native data.
Greedy decoding, the answer prefilled with "{" and cut at the first "}", as in unitag.py.

  tag      (GPU) writes <tags>: one line per instruction {"key", "task_category", "other_task_category", "raw"}, where
           key is the SHA-1 of the instruction. Appends, so a rerun continues where the last one stopped.
  summary  share of each primary tag per set (non-English samples) and in the English source -> <tags_dir>/task_
           distribution.csv, and per set and language -> task_distribution_lang.csv

Usage (from the scripts directory, like the other exp/ scripts):
  python ../exp/tag_tasks.py tag            # or: sbatch run_tag_tasks.sh
  python ../exp/tag_tasks.py summary
"""
import argparse, csv, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from str_utils import input_classification

SETS = ["translated", "localized", "native", "mixed", "trnat"]
TAGS = ["Information seeking", "Reasoning", "Planning", "Editing", "Coding & Debugging", "Math", "Role playing",
        "Data analysis", "Creative writing", "Advice seeking", "Brainstorming", "Others"]
CANON = {t.lower(): t for t in TAGS}
MAX_CHARS = 8000   # longer instructions are cut so that the prompt fits into max_model_len

def key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def read_sets(mix_dir):
    '''{set: rows} of the SFT sets that exist.'''
    out = {}
    for s in SETS:
        p = mix_dir / f"{s}.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                out[s] = [json.loads(l) for l in f if l.strip()]
    return out

def parse(text):
    '''(primary tag, other tags) of a tagger answer; the primary tag is None if it is not one of Magpie's.'''
    try:
        j = json.loads(text)
        primary = CANON.get(str(j["primary_tag"]).strip().lower())
        others = [CANON[t.strip().lower()] for t in j.get("other_tags", []) if isinstance(t, str)
                  and t.strip().lower() in CANON and CANON[t.strip().lower()] != primary]
        return primary, others
    except Exception:
        return None, []

def tag(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    sets = read_sets(args.mix_dir)
    print("sets:", {s: len(r) for s, r in sets.items()})
    texts = {}
    for rows in sets.values():
        for r in rows:
            t = r["messages"][0]["content"]
            texts.setdefault(key(t), t)
    done = set()
    if args.tags.exists():
        with open(args.tags, encoding="utf-8") as f:
            done = {json.loads(l)["key"] for l in f if l.strip()}
    todo = [k for k in sorted(texts) if k not in done]
    print(f"{len(texts)} distinct instructions, {len(done)} tagged already, {len(todo)} to do")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model_path)
    llm = LLM(model=args.model_path, dtype="bfloat16", trust_remote_code=True, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=args.enforce_eager,
              limit_mm_per_prompt={"image": 0})
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, stop=["}"], include_stop_str_in_output=True)
    prompt = lambda t: tok.apply_chat_template([{"role": "user", "content": input_classification(t[:MAX_CHARS])}],
                                               tokenize=False, add_generation_prompt=True) + "{"
    args.tags.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    for b in range(0, len(todo), args.batch_size):
        keys = todo[b:b + args.batch_size]
        outputs = llm.generate([prompt(texts[k]) for k in keys], params)
        with open(args.tags, "a", encoding="utf-8") as f:
            for k, o in zip(keys, outputs):
                raw = "{" + o.outputs[0].text.strip()
                raw = raw[:raw.rfind("}") + 1]
                primary, others = parse(raw)
                failed += primary is None
                f.write(json.dumps({"key": k, "task_category": primary, "other_task_category": others, "raw": raw},
                                   ensure_ascii=False) + "\n")
        print(f"{min(b + args.batch_size, len(todo))}/{len(todo)} tagged, {failed} without a valid primary tag",
              flush=True)

def summary(args):
    with open(args.tags, encoding="utf-8") as f:
        tags = {r["key"]: r["task_category"] for r in map(json.loads, f)}
    sets = read_sets(args.mix_dir)
    counts, lang_counts = defaultdict(Counter), defaultdict(Counter)
    for s, rows in sets.items():
        for r in rows:
            t = tags.get(key(r["messages"][0]["content"]), "missing") or "invalid"
            name = "english" if r["lang"] == "en" else s
            if r["lang"] == "en" and s != "translated":   # the English source is the same in every set
                continue
            counts[name][t] += 1
            if r["lang"] != "en":
                lang_counts[(s, r["lang"])][t] += 1
    cols = TAGS + ["invalid", "missing"]
    out = args.tags.parent
    with open(out / "task_distribution.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "n"] + cols)
        for name, c in counts.items():
            n = sum(c.values())
            w.writerow([name, n] + [f"{100 * c[t] / n:.2f}" for t in cols])
    with open(out / "task_distribution_lang.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "lang", "n"] + cols)
        for (s, l), c in sorted(lang_counts.items()):
            n = sum(c.values())
            w.writerow([s, l, n] + [f"{100 * c[t] / n:.2f}" for t in cols])
    names = list(counts)
    print(f"{'% of samples':20s}" + "".join(f"{n[:10]:>11s}" for n in names))
    for t in cols:
        if any(counts[n][t] for n in names):
            print(f"{t:20s}" + "".join(f"{100 * counts[n][t] / sum(counts[n].values()):11.1f}" for n in names))
    print("wrote", out / "task_distribution.csv", out / "task_distribution_lang.csv")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tag", "summary"])
    ap.add_argument("--mix_dir", type=Path, default=Path("../data_sft/mixes"))
    ap.add_argument("--tags", type=Path, default=Path("../data_sft/tags/task_tags.jsonl"))
    ap.add_argument("--model_path", default="google/gemma-3-27b-it")
    ap.add_argument("--batch_size", type=int, default=5000)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    ap.add_argument("--enforce_eager", action="store_true")
    args = ap.parse_args()
    tag(args) if args.step == "tag" else summary(args)

if __name__ == "__main__":
    main()
