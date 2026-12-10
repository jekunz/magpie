"""Tags for the instructions of the SFT sets: Magpie's task categories and open-ended topics.

  category  as in Magpie (exp/unitag.py, mission `classification`): one primary tag and a list of other tags from
            Magpie's 12 categories (Information seeking, Reasoning, Planning, Editing, Coding & Debugging, Math, Role
            playing, Data analysis, Creative writing, Advice seeking, Brainstorming, Others), with Magpie's prompt
            (str_utils.input_classification).
  topic     a free English label of what the instruction is about (1-4 words, lowercase, general enough to be shared by
            other instructions, e.g. "cooking", "personal finance", "python programming"). A label that is not plain
            lowercase Latin text of at most 4 words is asked for again with a reminder to answer in English (once);
            if it still fails, the topic is None. This catches labels in other scripts or with diacritics, not labels
            in another language written in plain Latin letters, so check the frequent labels in the summary.

The sets are read from data_sft/mixes, or from the Hub (jekunz/magpie-multilingual-ift-mixes) where there is no
local file. Every distinct instruction of the sets (the English source included) is tagged, in its own language; the prompts are in
English. Magpie tags with Llama-3-8B-Instruct; since most instructions here are not English, the default tagger is
gemma-3-27b-it, the model that generated the native data. Greedy decoding, the answer prefilled with "{" and cut at the
first "}", as in unitag.py.

  tag      (GPU) writes <tags_dir>/<mission>_tags.jsonl: one line per instruction with "key" (SHA-1 of the instruction),
           the tags and the "raw" answer. Appends, so a rerun continues where the last one stopped.
  summary  category: share of each primary tag per set (non-English samples) and in the English source ->
           category_distribution.csv, per set and language -> category_distribution_lang.csv.
           topic: number of samples per topic and set -> topic_distribution.csv, and the most frequent topics.

Usage (from the scripts directory, like the other exp/ scripts):
  python ../exp/tag_tasks.py tag --mission category     # or: sbatch run_tag_tasks.sh [category|topic]
  python ../exp/tag_tasks.py summary --mission category
"""
import argparse, csv, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from str_utils import input_classification

HUB = "jekunz/magpie-multilingual-ift-mixes"   # the SFT sets, used if there is no local copy
SETS = ["translated", "localized", "native", "mixed", "trnat"]
TAGS = ["Information seeking", "Reasoning", "Planning", "Editing", "Coding & Debugging", "Math", "Role playing",
        "Data analysis", "Creative writing", "Advice seeking", "Brainstorming", "Others"]
CANON = {t.lower(): t for t in TAGS}
MAX_CHARS = 8000   # longer instructions are cut so that the prompt fits into max_model_len
ENGLISH_LABEL = re.compile(r"[a-z0-9][a-z0-9 &'/+.-]*")
REMINDER = ("\n\nYour label must be in English, whatever the language of the user query: plain lowercase English words "
            "only, at most 4 words.")

def input_topic(input):
    return f'''
# Instruction

Please label the topic of the user query.

## User Query
```
{input}
```

## Labeling the topic
The user query may be written in any language. Name the subject area the query is about with a short label IN ENGLISH:
- 1 to 4 lowercase English words, a noun phrase (e.g. "cooking", "personal finance", "python programming",
  "european history", "relationships", "car maintenance")
- the subject the query is about, not the kind of task (not "translation", "question" or "advice")
- general enough that many other queries could share it (e.g. "baking", not "chocolate cake for a birthday")
- never in the language of the query

## Output Format
Now, please output the topic below in a json format by filling in the placeholder in <...>:
```
{{
    "topic": "<topic in english>"
}}
```
'''

def key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def read_sets(mix_dir):
    '''{set: rows} of the SFT sets that exist: <mix_dir>/<set>.jsonl, else the set on the Hub (as in sft.py).'''
    from datasets import get_dataset_config_names, load_dataset
    hub = set(get_dataset_config_names(HUB))
    out = {}
    for s in SETS:
        p = mix_dir / f"{s}.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                out[s] = [json.loads(l) for l in f if l.strip()]
        elif s in hub:
            out[s] = list(load_dataset(HUB, s, split="train"))
    if not out:
        sys.exit(f"no SFT sets found in {mix_dir} or {HUB}")
    print("sets:", {s: f"{len(r)} ({'local' if (mix_dir / f'{s}.jsonl').exists() else 'hub'})" for s, r in out.items()})
    return out

def parse_category(text):
    '''{"task_category", "other_task_category"}; the primary tag is None if it is not one of Magpie's.'''
    try:
        j = json.loads(text)
        primary = CANON.get(str(j["primary_tag"]).strip().lower())
        others = [CANON[t.strip().lower()] for t in j.get("other_tags", []) if isinstance(t, str)
                  and t.strip().lower() in CANON and CANON[t.strip().lower()] != primary]
        return {"task_category": primary, "other_task_category": others}
    except Exception:
        return {"task_category": None, "other_task_category": []}

def parse_topic(text):
    '''{"topic"}: the label, or None if it is not plain lowercase Latin text of at most 4 words.'''
    try:
        t = " ".join(str(json.loads(text)["topic"]).strip().lower().split()).strip(".")
    except Exception:
        return {"topic": None}
    ok = ENGLISH_LABEL.fullmatch(t) and len(t.split()) <= 4
    return {"topic": t if ok else None}

MISSIONS = {"category": (input_classification, parse_category, "task_category"),
            "topic": (input_topic, parse_topic, "topic")}

def tag(args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    template, parse, field = MISSIONS[args.mission]
    sets = read_sets(args.mix_dir)
    texts = {}
    for rows in sets.values():
        for r in rows:
            t = r["messages"][0]["content"]
            texts.setdefault(key(t), t)
    out = args.tags_dir / f"{args.mission}_tags.jsonl"
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["key"] for l in f if l.strip()}
    todo = [k for k in sorted(texts) if k not in done]
    print(f"{args.mission}: {len(texts)} distinct instructions, {len(done)} tagged already, {len(todo)} to do")
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model_path)
    llm = LLM(model=args.model_path, dtype="bfloat16", trust_remote_code=True, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=args.enforce_eager,
              limit_mm_per_prompt={"image": 0})
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, stop=["}"], include_stop_str_in_output=True)
    prompt = lambda t, extra="": tok.apply_chat_template(
        [{"role": "user", "content": template(t[:MAX_CHARS]) + extra}], tokenize=False, add_generation_prompt=True) + "{"

    def run(keys, extra=""):
        outputs = llm.generate([prompt(texts[k], extra) for k in keys], params)
        res = {}
        for k, o in zip(keys, outputs):
            raw = "{" + o.outputs[0].text.strip()
            raw = raw[:raw.rfind("}") + 1]
            res[k] = {"key": k, **parse(raw), "raw": raw}
        return res

    args.tags_dir.mkdir(parents=True, exist_ok=True)
    failed = retried = 0
    for b in range(0, len(todo), args.batch_size):
        res = run(todo[b:b + args.batch_size])
        if args.mission == "topic":   # ask again, with a reminder, for labels that are not plain English
            again = [k for k, r in res.items() if r["topic"] is None]
            retried += len(again)
            if again:
                res.update(run(again, REMINDER))
        failed += sum(r[field] is None for r in res.values())
        with open(out, "a", encoding="utf-8") as f:
            for r in res.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{min(b + args.batch_size, len(todo))}/{len(todo)} tagged, {retried} asked again, {failed} without a "
              f"valid {field}", flush=True)

def counts_per_set(args, field):
    '''{set: Counter(tag)} (English source as its own set, counted once) and {(set, lang): Counter(tag)}.'''
    with open(args.tags_dir / f"{args.mission}_tags.jsonl", encoding="utf-8") as f:
        tags = {r["key"]: r[field] for r in map(json.loads, f)}
    counts, lang_counts = defaultdict(Counter), defaultdict(Counter)
    for s, rows in read_sets(args.mix_dir).items():
        for r in rows:
            if r["lang"] == "en" and s != "translated":   # the English source is the same in every set
                continue
            t = tags.get(key(r["messages"][0]["content"]), "missing") or "invalid"
            counts["english" if r["lang"] == "en" else s][t] += 1
            if r["lang"] != "en":
                lang_counts[(s, r["lang"])][t] += 1
    return counts, lang_counts

def summary(args):
    if args.mission == "category":
        counts, lang_counts = counts_per_set(args, "task_category")
        cols = TAGS + ["invalid", "missing"]
        with open(args.tags_dir / "category_distribution.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["set", "n"] + cols)
            for name, c in counts.items():
                n = sum(c.values())
                w.writerow([name, n] + [f"{100 * c[t] / n:.2f}" for t in cols])
        with open(args.tags_dir / "category_distribution_lang.csv", "w", newline="") as f:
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
        print("wrote", args.tags_dir / "category_distribution.csv", args.tags_dir / "category_distribution_lang.csv")
    else:
        counts, _ = counts_per_set(args, "topic")
        names = list(counts)
        total = sum(counts.values(), Counter())
        with open(args.tags_dir / "topic_distribution.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["topic", "total"] + names)
            for t, n in total.most_common():
                w.writerow([t, n] + [counts[s][t] for s in names])
        for s in names:
            c = counts[s]
            n = sum(c.values())
            top = ", ".join(f"{t} {100 * k / n:.1f}" for t, k in c.most_common(args.top))
            print(f"{s}: {n} samples, {len(c)} distinct topics; top {args.top} (%): {top}\n")
        print("wrote", args.tags_dir / "topic_distribution.csv")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tag", "summary"])
    ap.add_argument("--mission", choices=list(MISSIONS), default="category")
    ap.add_argument("--mix_dir", type=Path, default=Path("../data_sft/mixes"))
    ap.add_argument("--tags_dir", type=Path, default=Path("../data_sft/tags"))
    ap.add_argument("--model_path", default="google/gemma-3-27b-it")
    ap.add_argument("--batch_size", type=int, default=5000)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    ap.add_argument("--enforce_eager", action="store_true")
    ap.add_argument("--top", type=int, default=25, help="summary of topics: number of most frequent topics to print")
    args = ap.parse_args()
    tag(args) if args.step == "tag" else summary(args)

if __name__ == "__main__":
    main()
