"""POS-tag the length-matched native/translated/localized sets with Stanza and compute syntactic-template metrics
(Shaib et al., 2024, "Detection and Measurement of Syntactic Templates in Generated Text").

Per set and field, on a fixed budget of Stanza words taken from the length-matched subsets (as in section 6 of
compare_datasets.ipynb):
- cr_pos:        gzip compression ratio of the UPOS tag sequence (higher = more repetitive structure)
- tpt_n:         templates per token: occurrences of the set's 100 most frequent POS n-grams / words
- trate_n:       template rate: share of texts that contain at least one of those templates
- en_overlap_n:  share of the set's top-100 templates that are also among the English source's top-100
- unique_pos_n:  distinct / total POS n-grams
for n = 4..8. n-grams do not cross text boundaries.

Usage: python pos_templates.py [--workers 2] [--full]
  default: 50k/150k Stanza words per set; tags in compare_out/pos_tags/, metrics in compare_out/pos_templates*.csv
  --full:  100k/1M words per set (the Unique-n budgets); tags in compare_out/pos_tags_full/, metrics per language in
           compare_out/pos_full/ (written as soon as a language is done) and combined in compare_out/pos_templates*_full.csv
Tagging is checkpointed every CHUNK texts (<set>.part.pkl), so a crashed run resumes where it stopped.

Responses are formatted in Markdown, so with punctuation the most frequent templates are bullet and bold markers
(e.g. PUNCT PUNCT NOUN PUNCT PUNCT PUNCT for "* **Term**:"). The metrics are therefore also computed on word tags
only (PUNCT and SYM removed), cut to the same budget for every set (WORD_BUDGET): compare_out/pos_templates_words.csv.
"""
import argparse, gzip, json, pickle, re
from functools import partial
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "compare_out"
CONFIGS = {   # Stanza words per set; word tags per set after removing PUNCT/SYM
    "small": {"tag_dir": OUT / "pos_tags", "budget": {"instruction": 50_000, "response": 150_000},
              "word_budget": {"instruction": 37_000, "response": 94_000}, "suffix": ""},
    "full": {"tag_dir": OUT / "pos_tags_full", "budget": {"instruction": 100_000, "response": 1_000_000},
             "word_budget": {"instruction": 72_000, "response": 600_000}, "suffix": "_full"},
}
CHUNK = 500   # texts per checkpoint
NS = range(4, 9)
TOP_K = 100
SEED = 42
FIELDS = ["instruction", "response"]
NO_STANZA = {"mk", "lb", "bs", "cnr"}

nb = json.load(open(HERE / "compare_datasets.ipynb"))
exec("".join(nb["cells"][1]["source"]))   # NATIVE_REPO, CONDITIONS, LANGS, RESOURCE, TIER

MATCH_BINS = np.unique(np.round(np.logspace(0, 4.2, 100)).astype(int))

def match_lengths(texts_by_cond, seed=SEED):
    '''Same as in compare_datasets.ipynb: equal number of texts per length bin in every condition.'''
    rng = np.random.default_rng(seed)
    bins = {c: np.digitize([len(t.split()) for t in ts], MATCH_BINS) for c, ts in texts_by_cond.items()}
    keep = {c: [] for c in texts_by_cond}
    for b in np.unique(np.concatenate(list(bins.values()))):
        idx = {c: np.flatnonzero(bins[c] == b) for c in texts_by_cond}
        k = min(len(i) for i in idx.values())
        for c, i in idx.items():
            keep[c].extend(rng.choice(i, k, replace=False).tolist())
    return {c: [texts_by_cond[c][i] for i in sorted(keep[c])] for c in texts_by_cond}

def load(repo, config):
    from datasets import load_dataset
    return load_dataset(repo, config, split="train").to_pandas()

def tag(nlp, texts, budget, part):
    '''UPOS sequence per text for texts in seeded random order until `budget` words; the last text is cut.
    Progress is saved to `part` after every CHUNK texts and resumed from there.'''
    order = np.random.default_rng(SEED).permutation(len(texts))
    picked, n = [], 0
    for i in order:                       # whitespace words as a cheap overestimate of what is needed
        picked.append(texts[i])
        n += len(texts[i].split())
        if n >= budget * 1.15:
            break
    import stanza
    done = pickle.load(open(part, "rb")) if part.exists() else []
    for k in range(len(done), len(picked), CHUNK):
        docs = nlp.bulk_process([stanza.Document([], text=t) for t in picked[k:k + CHUNK]])
        done += [[w.upos for s in d.sentences for w in s.words] for d in docs]
        pickle.dump(done, open(part, "wb"))
        if sum(map(len, done)) >= budget:
            break
    out, n = [], 0
    for tags in done:
        if n + len(tags) >= budget:
            out.append(tags[:budget - n])
            return out
        out.append(tags)
        n += len(tags)
    print(f"  warning: only {n} words (< {budget})", flush=True)
    return out

def tag_language(code, cfg="small"):
    TAG_DIR, BUDGET = CONFIGS[cfg]["tag_dir"], CONFIGS[cfg]["budget"]
    import stanza, torch
    torch.set_num_threads(4)
    todo = [(c, f) for c in (["english"] if code == "en" else list(CONDITIONS)) for f in FIELDS
            if not (TAG_DIR / f"{c}_{code}_{f}.pkl").exists()]
    if not todo:
        return code
    resources = json.load(open(Path(stanza.resources.common.DEFAULT_MODEL_DIR) / "resources.json"))
    processors = "tokenize,mwt,pos" if "mwt" in resources[code]["default_processors"] else "tokenize,pos"
    stanza.download(code, processors=processors, logging_level="WARN")
    nlp = stanza.Pipeline(code, processors=processors, device="cpu", logging_level="WARN",
                          tokenize_batch_size=64, pos_batch_size=3000)
    if code == "en":
        texts = {"english": {f: load(NATIVE_REPO, "en")[f].fillna("").tolist() for f in FIELDS}}
    else:
        dfs = {c: load(r, code) for c, r in CONDITIONS.items()}
        texts = {c: {} for c in dfs}
        for f in FIELDS:
            for c, ts in match_lengths({c: df[f].fillna("").tolist() for c, df in dfs.items()}).items():
                texts[c][f] = ts
    for c, f in todo:
        part = TAG_DIR / f"{c}_{code}_{f}.part.pkl"
        tags = tag(nlp, texts[c][f], BUDGET[f], part)
        pickle.dump(tags, open(TAG_DIR / f"{c}_{code}_{f}.pkl", "wb"))
        part.unlink()
        print(f"  {code} {c} {f}: {sum(map(len, tags))} words, {len(tags)} texts", flush=True)
    return code

def ngrams(tags, n):
    return [tuple(t[i:i + n]) for t in tags for i in range(len(t) - n + 1)]

def metrics(tags, en_top):
    words = sum(map(len, tags))
    seq = "\n".join(" ".join(t) for t in tags).encode()
    row = {"words": words, "texts": len(tags), "cr_pos": len(seq) / len(gzip.compress(seq))}
    top = {}
    for n in NS:
        grams = ngrams(tags, n)
        counts = Counter(grams)
        top[n] = {g for g, _ in counts.most_common(TOP_K)}
        row[f"unique_pos_{n}"] = len(counts) / max(len(grams), 1)
        row[f"tpt_{n}"] = sum(counts[g] for g in top[n]) / words
        row[f"trate_{n}"] = float(np.mean([any(g in top[n] for g in ngrams([t], n)) for t in tags]))
        if en_top is not None:
            row[f"en_overlap_{n}"] = len(top[n] & en_top[n]) / TOP_K
    return row, top

def words_only(tags, budget):
    out, n = [], 0
    for t in tags:
        t = [x for x in t if x not in ("PUNCT", "SYM")]
        if n + len(t) >= budget:
            out.append(t[:budget - n])
            return out
        out.append(t)
        n += len(t)
    raise ValueError(f"only {n} word tags (< {budget})")

def compute(prep, path, tag_dir, codes=None):
    rows, en_top = [], {}
    for f in FIELDS:
        _, en_top[f] = metrics(prep(pickle.load(open(tag_dir / f"english_en_{f}.pkl", "rb")), f), None)
    for p in sorted(tag_dir.glob("*_*_*.pkl")):
        if p.name.endswith(".part.pkl"):
            continue
        cond, code, field = p.stem.split("_")
        if codes is not None and code not in codes:
            continue
        row, _ = metrics(prep(pickle.load(open(p, "rb")), field), en_top[field] if code != "en" else None)
        rows.append({"lang": code, "tier": TIER.get(code), "condition": cond, "field": field, **row})
    pd.DataFrame(rows).to_csv(path, index=False)
    print("wrote", path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--full", action="store_true", help="Unique-n budgets (100k/1M words per set)")
    args = ap.parse_args()
    cfg = "full" if args.full else "small"
    tag_dir, wb, sfx = CONFIGS[cfg]["tag_dir"], CONFIGS[cfg]["word_budget"], CONFIGS[cfg]["suffix"]
    per_lang = OUT / f"pos{sfx or '_small'}"
    tag_dir.mkdir(parents=True, exist_ok=True)
    per_lang.mkdir(parents=True, exist_ok=True)
    prep = {"": lambda tags, field: tags, "_words": lambda tags, field: words_only(tags, wb[field])}

    tag_language("en", cfg)   # the English source is the reference for en_overlap
    print("done en", flush=True)
    codes = [c for c in LANGS if c not in NO_STANZA]
    with Pool(args.workers) as pool:
        for code in pool.imap_unordered(partial(tag_language, cfg=cfg), codes):
            for name, fn in prep.items():
                compute(fn, per_lang / f"pos_templates{name}_{code}.csv", tag_dir, codes={code})
            print(f"done {code}", flush=True)

    for name, fn in prep.items():
        compute(fn, OUT / f"pos_templates{name}{sfx}.csv", tag_dir)

if __name__ == "__main__":
    main()
