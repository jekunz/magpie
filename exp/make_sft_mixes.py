"""Build the four multilingual SFT training sets: 100k samples from the 38 languages (equal share per language) plus
the full English source (20k), i.e. 120k samples per set. The 100k non-English samples are:

  translated   standard translation of the English source
  localized    translation with localization
  native       generated directly in the language
  mixed        half localized, half native (per language)

The translated and localized data of all languages are translations of the same 20k English samples, so 100k samples
need every English sample about 5 times. To keep the repetition as low as possible, every English sample is used
equally often (in different languages): 5 times in `translated`/`localized`, 2-3 times in `mixed`.
`translated` and `localized` use the same (language, English sample) pairs, so they differ only in the translation.
`mixed` is a subset of `localized` + `native`. Pairs whose translation or localization is truncated are not used.

Usage: python exp/make_sft_mixes.py [--out data_sft/mixes] [--n 100000] [--seed 42]
Writes <out>/<set>.jsonl (shuffled) with {"messages": [...], "lang", "condition", "id"} per line and a summary to stdout.
"""
import argparse, json
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset, get_dataset_config_names

REPOS = {
    "native": "jekunz/magpie-filtered-20k",
    "translated": "jekunz/magpie-filtered-20k-translated-from-en",
    "localized": "jekunz/magpie-filtered-20k-translated-from-en-with-localization",
}

def quotas(langs, n):
    '''Equal number of samples per language; the remainder goes to the first languages.'''
    q, r = divmod(n, len(langs))
    return {l: q + (i < r) for i, l in enumerate(langs)}

def balanced_pick(langs, quota, valid, rng, uses=None):
    '''For each language pick quota[l] of its valid ids, always among the ids used least so far across languages.
    Returns {lang: [ids]} and the use counts.'''
    uses = Counter() if uses is None else uses
    out = {}
    for l in rng.permutation(langs):
        cand = list(valid[l])
        tiebreak = rng.random(len(cand))
        order = np.lexsort((tiebreak, [uses[i] for i in cand]))   # fewest uses first, random among equals
        out[l] = [cand[k] for k in order[:quota[l]]]
        uses.update(out[l])
    # Languages picked late may have run out of least-used ids (truncated pairs), so swap ids used more than
    # necessary for ids used less, within a language, until no swap lowers the spread.
    for l in rng.permutation(langs):
        picked = set(out[l])
        free = sorted(set(valid[l]) - picked, key=lambda i: uses[i])
        for k, o in enumerate(sorted(out[l], key=lambda i: -uses[i])):
            while free and uses[free[0]] < uses[o] - 1 and free[0] in picked:
                free.pop(0)
            if not free or uses[free[0]] >= uses[o] - 1:
                break
            u = free.pop(0)
            out[l][out[l].index(o)] = u
            picked.add(u); picked.discard(o)
            uses[o] -= 1; uses[u] += 1
    return out, uses

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft/mixes")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    langs = sorted(set(get_dataset_config_names(REPOS["translated"])) & set(get_dataset_config_names(REPOS["localized"]))
                   & set(get_dataset_config_names(REPOS["native"])) - {"en"})
    data = {c: {l: load_dataset(r, l, split="train").to_pandas().set_index("id", drop=False) for l in langs}
            for c, r in REPOS.items()}
    quota = quotas(langs, args.n)

    # translated / localized: same pairs, every English sample used equally often
    ok = lambda d: set(d.index[d["truncated"].astype(str) != "True"])
    valid = {l: sorted(ok(data["translated"][l]) & ok(data["localized"][l])) for l in langs}
    tr_ids, tr_uses = balanced_pick(langs, quota, valid, rng)

    # native: random samples per language
    nat_ids = {l: list(rng.choice(data["native"][l].index, quota[l], replace=False)) for l in langs}

    # mixed: per language half localized (from the localized set, again balancing the English samples), half native
    loc_q = {l: quota[l] // 2 + (quota[l] % 2) * (i % 2) for i, l in enumerate(langs)}
    mix_loc, mix_uses = balanced_pick(langs, loc_q, {l: tr_ids[l] for l in langs}, rng)
    mix_nat = {l: nat_ids[l][:quota[l] - loc_q[l]] for l in langs}

    def rows(cond, ids):
        for l in langs:
            d = data[cond][l].loc[ids[l]]
            for r in d.itertuples():
                yield {"messages": [{"role": "user", "content": r.instruction},
                                    {"role": "assistant", "content": r.response}],
                       "lang": l, "condition": cond, "id": str(r.id)}

    sets = {"translated": list(rows("translated", tr_ids)), "localized": list(rows("localized", tr_ids)),
            "native": list(rows("native", nat_ids)),
            "mixed": list(rows("localized", mix_loc)) + list(rows("native", mix_nat))}
    # the full English source is added to every set
    en = load_dataset(REPOS["native"], "en", split="train").to_pandas()
    en_rows = [{"messages": [{"role": "user", "content": r.instruction}, {"role": "assistant", "content": r.response}],
                "lang": "en", "condition": "english", "id": str(r.id)} for r in en.itertuples()]
    for rs in sets.values():
        rs.extend(en_rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in sets.items():
        order = rng.permutation(len(rs))
        with open(out / f"{name}.jsonl", "w") as f:
            for k in order:
                f.write(json.dumps(rs[k], ensure_ascii=False) + "\n")
        per_lang = Counter(r["lang"] for r in rs)
        per_lang.pop("en")
        print(f"{name}: {len(rs)} samples, {min(per_lang.values())}-{max(per_lang.values())} per non-English language, "
              f"conditions {dict(Counter(r['condition'] for r in rs))}")
    for name, u in [("translated/localized", tr_uses), ("mixed (localized part)", mix_uses)]:
        print(f"{name}: English samples used {dict(sorted(Counter(u.values()).items()))} times "
              f"({len(u)} distinct of 20000)")

if __name__ == "__main__":
    main()
