"""Figures for the MultiBLiMP and FLORES+ results of the fine-tuned Prelude and Apertus models, from the summary.csv
written by exp/eval_summary.py. Same colours and style as exp/plot_euroeval.py; base models are not plotted.

  flores_overview.pdf:   chrF++ per prompt language, mean over 37 languages, one panel per base model and direction
  flores_langs_xxen.pdf: chrF++ per language for xx->en, one row per base model and prompt language
  multiblimp_langs.pdf:  per language, accuracy of Loc, Nat and Mix minus Tr (and the mean over languages)

Usage: python exp/plot_eval.py eval_results/summary.csv paper/figures
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_euroeval import CONDITIONS, FAMILIES, GRID, INK, MUTED, style

DIRECTIONS = [("en-xx", "English → language"), ("xx-en", "language → English")]
PROMPTS = ["en", "native"]   # instruction in English or in the non-English language of the pair

def prompt_label(direction, prompt):
    '''The non-English instruction is in the target language for en->xx and in the source language for xx->en.'''
    if prompt == "en":
        return "English prompt"
    return "Target-language prompt" if direction == "en-xx" else "Source-language prompt"

def save(fig, out, name):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}", bbox_inches="tight", dpi=200)
    plt.close(fig)

def finish(ax, ylabel=None, title=None):
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=3)

def flores_overview(d, out):
    '''One panel per base model and direction: chrF++ is scored in the target language, so en->xx (37 target
    languages) and xx->en (English) are not comparable and are kept apart.'''
    f = d[(d.task == "flores") & (d.metric == "chrf++")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex="col")
    n, width = len(CONDITIONS), 0.19
    for row, (fam, title) in zip(axes, FAMILIES):
        for ax, (direction, name) in zip(row, DIRECTIONS):
            for k, (cond, label, colour) in enumerate(CONDITIONS):
                m = f[(f.model == f"{fam}-{cond}") & (f.direction == direction)]
                vals = [m[m.prompt == p].value.mean() for p in PROMPTS]
                xs = [g + (k - (n - 1) / 2) * width for g in range(len(PROMPTS))]
                ax.bar(xs, vals, width, color=colour, edgecolor="white", linewidth=0.6, label=label, zorder=2)
            ax.set_xticks(range(len(PROMPTS)), [prompt_label(direction, p) for p in PROMPTS])
            ax.tick_params(axis="x", length=0)
            ax.set_ylim(0, 70)
            finish(ax, "chrF++" if ax is row[0] else None, f"{title}: {name}")
    axes[0][1].legend(ncol=n, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.12), handlelength=1.0,
                      columnspacing=1.2, fontsize=8)
    fig.tight_layout(h_pad=1.0, w_pad=2.5)
    save(fig, out, "flores_overview")

def flores_langs(d, out):
    f = d[(d.task == "flores") & (d.metric == "chrf++") & (d.direction == "xx-en")]
    rows = [(fam, title, p) for fam, title in FAMILIES for p in ("en", "native")]
    # languages ordered by the Nat score of Prelude with the source-language prompt
    ref = f[(f.model == "prelude-native") & (f.prompt == "native")].set_index("lang").value
    langs = list(ref.sort_values(ascending=False).index)
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.0, 5.2), sharex=True, sharey=True)
    for ax, (fam, title, p) in zip(axes, rows):
        for k, (cond, label, colour) in enumerate(CONDITIONS):
            m = f[(f.model == f"{fam}-{cond}") & (f.prompt == p)].set_index("lang").value
            xs = [x + (k - 1.5) * 0.18 for x in range(len(langs))]
            ax.scatter(xs, [m[l] for l in langs], s=9, color=colour, label=label, linewidth=0, zorder=3)
        for x in range(len(langs) - 1):
            ax.axvline(x + 0.5, color=GRID, linewidth=0.4, zorder=0)
        ax.set_ylim(0, 80)
        ax.set_yticks(range(0, 81, 20))
        finish(ax, "chrF++", f"{title}, xx→en, {'English' if p == 'en' else 'source-language'} prompt")
    axes[-1].set_xticks(range(len(langs)), langs)
    axes[-1].tick_params(axis="x", length=0)
    axes[-1].set_xlim(-0.6, len(langs) - 0.4)
    axes[0].legend(ncol=len(CONDITIONS), frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.08),
                   handletextpad=0.1, columnspacing=1.0, fontsize=8, markerscale=1.5)
    fig.tight_layout(h_pad=0.6)
    save(fig, out, "flores_langs_xxen")

def multiblimp_langs(d, out):
    mb = d[(d.task == "multiblimp") & (d.metric == "accuracy")]
    compared = [c for c in CONDITIONS if c[0] != "translated"]
    diffs = {}
    for fam, _ in FAMILIES:
        tr = mb[mb.model == f"{fam}-translated"].set_index("lang").value
        for cond, _, _ in compared:
            diffs[(fam, cond)] = mb[mb.model == f"{fam}-{cond}"].set_index("lang").value - tr
    langs = list(diffs[("prelude", "native")].sort_values().index)   # Nat - Tr for Prelude, largest at the top
    # number of pairs for the small sets, where one pair is several points; hr is the Serbo-Croatian set
    n = mb[mb.model == "prelude-translated"].set_index("lang")["n"]
    labels = [("hbs" if l == "hr" else l) + (f" ({n[l]})" if n[l] < 500 else "") for l in langs] + ["Mean"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 5.0), sharey=True, sharex=True)
    for ax, (fam, title) in zip(axes, FAMILIES):
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        for k, (cond, label, colour) in enumerate(compared):
            s = diffs[(fam, cond)]
            vals = [s[l] for l in langs] + [s.mean()]
            ys = [y + (k - 1) * 0.22 for y in range(len(labels))]
            ax.scatter(vals, ys, s=12, color=colour, label=f"{label} $-$ Tr", linewidth=0, zorder=3)
        for y in range(len(labels) - 1):
            ax.axhline(y + 0.5, color=GRID, linewidth=0.4, zorder=0)
        ax.axhline(len(langs) - 0.5, color=MUTED, linewidth=0.6, zorder=1)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Difference from Tr in accuracy (points)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=3)
    axes[0].set_ylim(-0.6, len(labels) - 0.4)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[1].legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.02), handletextpad=0.1,
                   columnspacing=1.2, fontsize=8, markerscale=1.5)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "multiblimp_langs")

def main():
    d = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    style()
    flores_overview(d, out)
    flores_langs(d, out)
    multiblimp_langs(d, out)
    print("wrote", *(out / f"{n}.pdf" for n in ("flores_overview", "flores_langs_xxen", "multiblimp_langs")))

if __name__ == "__main__":
    main()
