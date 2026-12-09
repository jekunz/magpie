"""Figures for the EuroEval results of the fine-tuned Prelude and Apertus models.

  euroeval_tasks.pdf: mean score per task (and overall), one panel per base model
  euroeval_langs.pdf: per language, mean score of Loc, Nat and Mix minus Tr, one panel per base model

Reads the results of EuroEval 15 and of EuroEval 18 (scripts/run_euroeval.sh), whose records have another format.
Scores are EuroEval's main metric per task (MCC for classification, acceptability, knowledge and common-sense
reasoning; micro-F1 without MISC for NER; F1 for reading comprehension; BERTScore (15) or chrF3++ (18) for
summarization; instruction accuracy for instruction following; cell-wise accuracy for the logic puzzles), x100. The
EuroEval 18 hallucination and European-values tasks measure behaviour rather than ability and are left out. Only tasks
with results are plotted. If a dataset was evaluated twice, the later record is used.

Usage: python exp/plot_euroeval.py eval_results/euroeval/euroeval_benchmark_results.jsonl paper/figures [prelude|apertus]
"""
import ast, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# main metric per task, the first one that a record has (summarization: EuroEval 15, then 18)
MAIN = {"sentiment-classification": ["test_mcc"], "linguistic-acceptability": ["test_mcc"],
        "named-entity-recognition": ["test_micro_f1_no_misc"], "reading-comprehension": ["test_f1"],
        "summarization": ["test_bertscore", "test_chr_f3pp"], "knowledge": ["test_mcc"],
        "common-sense-reasoning": ["test_mcc"], "instruction-following": ["test_instruction_accuracy"],
        "logical-reasoning": ["test_cell_wise_accuracy"]}
TASKS = [("sentiment-classification", "Sentiment"), ("linguistic-acceptability", "Accept-\nability"),
         ("named-entity-recognition", "NER"), ("reading-comprehension", "Reading\ncomp."),
         ("knowledge", "Knowledge"), ("common-sense-reasoning", "Common\nsense"), ("summarization", "Summari-\nzation"),
         ("instruction-following", "Instruction\nfollowing"), ("logical-reasoning", "Logic\npuzzles")]
FAMILIES = [("prelude", "Prelude 9B"), ("apertus", "Apertus 1.5 8B")]
# condition, label, colour (categorical slots 1-4 in fixed order). The base models are not plotted: EuroEval
# evaluates them as base models, the fine-tuned ones as instruction-tuned models, so the scores are not comparable.
CONDITIONS = [("translated", "Tr", "#2a78d6"), ("localized", "Loc", "#eb6834"), ("native", "Nat", "#1baf7a"),
              ("mixed", "Mix", "#eda100")]
LANG_NAMES = {"da": "Danish", "sv": "Swedish", "no": "Norwegian", "is": "Icelandic", "fo": "Faroese",
              "de": "German", "nl": "Dutch", "fr": "French", "it": "Italian", "es": "Spanish", "pt": "Portuguese",
              "fi": "Finnish", "pl": "Polish", "et": "Estonian", "lv": "Latvian", "lt": "Lithuanian", "cs": "Czech",
              "sk": "Slovak", "uk": "Ukrainian", "bg": "Bulgarian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

def model_key(model):
    '''(family, condition) for our models, None for others.'''
    m = model.lower().replace("apertus-v1.5-8b-base", "apertus-base")   # Hub name of the Apertus base model
    for fam, _ in FAMILIES:
        for cond, _, _ in CONDITIONS:
            if f"{fam}-{cond}" in m:   # openeurollm/prelude-base, .../apertus-base-text, .../prelude-native/final
                return fam, cond
    return None

def load(path):
    text, dec, i, recs = open(path).read(), json.JSONDecoder(), 0, []
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i < len(text):
            obj, i = dec.raw_decode(text, i)
            recs.append(obj)
    scores, task, lang = {}, {}, {}
    for r in map(normalise, recs):
        key = model_key(r["model"])
        if key is None or r["task"] not in MAIN:
            continue
        scores[key + (r["dataset"],)] = next(r["scores"][m] for m in MAIN[r["task"]] if m in r["scores"])
        task[r["dataset"]] = r["task"]
        lang[r["dataset"]] = {"nb": "no", "nn": "no"}.get(r["language"], r["language"])
    return scores, task, lang

def normalise(r):
    '''model, task, dataset, first language and {metric: score} of a EuroEval 15 or 18 record.'''
    if "eval_library" in r:   # EuroEval 18
        a = r["eval_library"]["additional_details"]
        return {"model": r["model_info"]["name"], "task": a["task"], "dataset": a["dataset"],
                "language": json.loads(a["languages"])[0],
                "scores": {e["evaluation_name"]: e["score_details"]["score"] for e in r["evaluation_results"]}}
    res = ast.literal_eval(r["results"]) if isinstance(r["results"], str) else r["results"]
    return {"model": r["model"], "task": r["task"], "dataset": r["dataset"], "language": r["dataset_languages"][0],
            "scores": res["total"]}

def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})

def common_datasets(scores, fam):
    sets = [{d for (f, c, d) in scores if f == fam and c == cond} for cond, _, _ in CONDITIONS]
    return set.intersection(*sets)

def plot_tasks(scores, task, out, families):
    fig, axes = plt.subplots(len(families), 1, figsize=(7.0, 0.3 + 1.8 * len(families)), sharex=True, squeeze=False)
    axes = axes[:, 0]
    present = {task[d] for fam, _ in families for d in common_datasets(scores, fam)}
    groups = [t for t, _ in TASKS if t in present] + ["overall"]
    labels = [l for t, l in TASKS if t in present] + ["Overall"]
    n, width = len(CONDITIONS), 0.19
    for ax, (fam, title) in zip(axes, families):
        ds = common_datasets(scores, fam)
        for k, (cond, label, colour) in enumerate(CONDITIONS):
            vals = [mean(scores[(fam, cond, d)] for d in ds if g == "overall" or task[d] == g) for g in groups]
            xs = [g + (k - (n - 1) / 2) * width for g in range(len(groups))]
            ax.bar(xs, vals, width, color=colour, edgecolor="white", linewidth=0.6, label=label, zorder=2)
        ax.axvline(len(groups) - 1.5, color=GRID, linewidth=0.8, zorder=1)
        ax.set_ylim(0, 80)
        ax.set_yticks(range(0, 81, 20))
        ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("Score")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=3)
    axes[-1].set_xticks(range(len(groups)), labels)
    axes[-1].tick_params(axis="x", length=0)
    axes[0].legend(ncol=n, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.02), handlelength=1.0,
                   columnspacing=1.2, fontsize=8)
    fig.tight_layout(h_pad=0.8)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)

def plot_langs(scores, lang, out, families):
    '''Per language: mean score of Loc, Nat and Mix minus that of Tr (same datasets).'''
    n_langs = len({lang[d] for fam, _ in families for d in common_datasets(scores, fam)})
    fig, axes = plt.subplots(1, len(families), figsize=(3.6 * len(families), 0.6 + 0.2 * n_langs), sharey=True,
                             sharex=True, squeeze=False)
    axes = axes[0]
    compared = [c for c in CONDITIONS if c[0] != "translated"]
    langs = None
    for ax, (fam, title) in zip(axes, families):
        ds = common_datasets(scores, fam)
        per = {(cond, l): mean(scores[(fam, cond, d)] for d in ds if lang[d] == l)
               for cond, _, _ in CONDITIONS for l in {lang[d] for d in ds}}
        diff = {(c, l): per[(c, l)] - per[("translated", l)] for c, _, _ in compared for l in {l for _, l in per}}
        if langs is None:   # order by Nat - Tr for the first family, largest at the top
            langs = sorted({l for _, l in per}, key=lambda l: diff[("native", l)])
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        for k, (cond, label, colour) in enumerate(compared):
            ys = [y + (k - 1) * 0.22 for y in range(len(langs))]
            ax.scatter([diff[(cond, l)] for l in langs], ys, s=20, color=colour, label=f"{label} $-$ Tr",
                       edgecolor="white", linewidth=0.6, zorder=3)
        for y in range(len(langs) - 1):
            ax.axhline(y + 0.5, color=GRID, linewidth=0.5, zorder=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Difference from Tr (mean score over\nthe language's datasets)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=3)
    axes[0].set_ylim(-0.6, len(langs) - 0.4)
    axes[0].set_yticks(range(len(langs)), [LANG_NAMES.get(l, l) for l in langs])
    axes[-1].legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.04), handletextpad=0.2,
                   columnspacing=1.2, fontsize=8)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)

def main():
    scores, task, lang = load(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    # optional third argument: one family only, e.g. apertus -> euroeval_tasks_apertus.pdf
    families = [f for f in FAMILIES if len(sys.argv) < 4 or f[0] == sys.argv[3]]
    tag = f"_{sys.argv[3]}" if len(sys.argv) > 3 else ""
    style()
    for suffix in ("pdf", "png"):
        plot_tasks(scores, task, out / f"euroeval_tasks{tag}.{suffix}", families)
        plot_langs(scores, lang, out / f"euroeval_langs{tag}.{suffix}", families)
    print("wrote", out / f"euroeval_tasks{tag}.pdf", out / f"euroeval_langs{tag}.pdf")

if __name__ == "__main__":
    main()
