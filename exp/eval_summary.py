"""Score the outputs of exp/evaluate.py for all evaluated models.

  MultiBLiMP: accuracy (share of pairs with delta > 0, summed log-probabilities as in the official evaluation) and
              accuracy_mean (the same with per-token mean log-probabilities)
  FLORES+:    translation re-extracted from the raw answer (extract: skips a preamble line such as "Translation:"),
              corpus BLEU (sacreBLEU defaults, 13a tokenization) and chrF++ (sacreBLEU chrF, word_order=2), per prompt setup
              (instruction in English or in the non-English language of the pair)

Usage: python exp/eval_summary.py [eval_results]
Writes <dir>/summary.csv (long format: model, task, prompt, lang, direction, metric, value) and prints the means.
"""
import json, sys
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

def extract(raw):
    '''Translation from a raw answer: the first non-empty line, skipping a preamble line ending in a colon
    ("Týðingin er:", "Here is the translation:") when more lines follow.'''
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    if len(lines) > 1 and lines[0].endswith(":"):
        lines = lines[1:]
    return lines[0] if lines else ""

def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "eval_results")
    bleu, chrf = BLEU(), CHRF(word_order=2)
    rows = []
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted((mdir / "multiblimp").glob("*.tsv")):
            d = pd.read_csv(f, sep="\t")
            for metric, col in [("accuracy", "delta"), ("accuracy_mean", "delta_mean")]:
                rows.append({"model": mdir.name, "task": "multiblimp", "prompt": "", "lang": f.stem, "direction": "",
                             "metric": metric, "value": 100 * (d[col] > 0).mean(), "n": len(d)})
        for f in sorted((mdir / "flores").glob("*/*.jsonl")):
            src, tgt = f.stem.split("-")
            d = [json.loads(l) for l in open(f)]
            hyps, refs = [extract(x["raw"]) for x in d], [[x["ref"] for x in d]]
            lang, direction = (tgt, "en-xx") if src == "en" else (src, "xx-en")
            for metric, m in [("bleu", bleu), ("chrf++", chrf)]:
                rows.append({"model": mdir.name, "task": "flores", "prompt": f.parent.name, "lang": lang,
                             "direction": direction,
                             "metric": metric, "value": m.corpus_score(hyps, refs).score, "n": len(d)})
    df = pd.DataFrame(rows)
    df.to_csv(root / "summary.csv", index=False)
    print("wrote", root / "summary.csv")
    means = df.groupby(["task", "prompt", "direction", "metric", "model"])["value"].mean().unstack("model")
    print(means.round(2).to_string())

if __name__ == "__main__":
    main()
