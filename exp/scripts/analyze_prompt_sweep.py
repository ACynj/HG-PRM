#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/analyze_prompt_sweep.py — 审稿 R4-5: 提示词/问题改写与上下文歧义扫描的汇总表
基线 = results_main.jsonl (ordering seed 0, 原提示); 变体 = results_prompt_<v>.jsonl
输出 outputs/prompt_sweep_summary.json + LaTeX 表 fragments → outputs/table_prompt_sweep.tex
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

VARIANTS = [  # (tag, 名称, 类别)
    ("main", "Original prompt (base)", "base"),
    ("prompt_ins2", "Instruction paraphrase 1", "instruction"),
    ("prompt_ins3", "Instruction paraphrase 2 (no verbatim-copy instruction)", "instruction"),
    ("prompt_ins4", "Instruction paraphrase 3", "instruction"),
    ("prompt_q2", "Question paraphrase 1", "question"),
    ("prompt_q3", "Question paraphrase 2", "question"),
    ("prompt_amb_notype", "Ambiguous context: neighbor types hidden", "ambiguity"),
    ("prompt_amb_nohint", "Ambiguous context: answer-type hint removed", "ambiguity"),
]
METHODS = ["greedy", "sc", "tokbon", "beam"]


def load(tag):
    recs = [json.loads(l) for l in (OUT / f"results_{tag}.jsonl").read_text().splitlines()]
    recs = [r for r in recs if "error" not in r]
    return list({(r["method"], r["qid"]): r for r in recs}.values())


def acc(rs):
    return 100 * sum(r["correct"] for r in rs) / max(1, len(rs))


def viol(rs):
    return sum(r["type_violations"] for r in rs) / max(1, len(rs))


def main():
    table = {}
    for tag, name, cat in VARIANTS:
        recs = load(tag)
        row = {}
        for m in METHODS:
            rs = [r for r in recs if r["method"] == m]
            row[m] = {"acc": acc(rs) if rs else None, "viol": viol(rs) if rs else None,
                      "n": len(rs)}
        table[tag] = {"name": name, "cat": cat, **row}
    # 跨提示上下文的 mean ± range
    spread = {}
    for m in METHODS:
        vals = [table[t][m]["acc"] for t, _, _ in VARIANTS if table[t][m]["acc"] is not None]
        spread[m] = {"mean": statistics.mean(vals), "min": min(vals), "max": max(vals),
                     "range": max(vals) - min(vals), "n_ctx": len(vals)}
    margins = {t: {"beam-greedy": table[t]["beam"]["acc"] - table[t]["greedy"]["acc"],
                   "beam-tokbon": table[t]["beam"]["acc"] - table[t]["tokbon"]["acc"]}
               for t, _, _ in VARIANTS}
    summary = {"table": table, "spread": spread, "margins": margins}
    (OUT / "prompt_sweep_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    # 控制台
    print(f"{'context':52s} " + " ".join(f"{m:>8s}" for m in METHODS) + "  viol(beam)")
    for t, name, _ in VARIANTS:
        r = table[t]
        print(f"{name:52s} " + " ".join(
            (f"{r[m]['acc']:8.1f}" if r[m]["acc"] is not None else "     n/a") for m in METHODS)
            + f"  {r['beam']['viol']:.3f}")
    print("\nmean±range over contexts:")
    for m in METHODS:
        s = spread[m]
        print(f"  {m:7s} {s['mean']:.1f} ± {s['range']/2:.1f}  (min {s['min']:.1f}, max {s['max']:.1f}, n_ctx={s['n_ctx']})")
    print("\nmargins beam−greedy:", {t: round(v['beam-greedy'], 1) for t, v in margins.items()})

    # LaTeX 表 (elsarticle booktabs)
    L = [r"\begin{table}[t]\centering", r"\caption{Prompt-phrasing and context-ambiguity sweep "
         r"(UMLS, ordering seed 0, 160 questions). Each row is a different prompt context: two "
         r"paraphrases of the step-selection instruction, two paraphrases of the question head, and "
         r"two degraded-context variants (neighbor type annotations hidden; answer-type hint removed). "
         r"All methods share the same context within a row. Hits@1\%; last column: type violations per "
         r"question for \method{}.}", r"\label{tab:promptsweep}", r"\small\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lccccc}\toprule",
         r"Prompt context & Greedy & SC & TokBoN & \method{} & Viol./q \\ \midrule"]
    for t, name, _ in VARIANTS:
        r = table[t]
        bold = max(r[m]["acc"] for m in METHODS)
        cells = []
        for m in METHODS:
            v = r[m]["acc"]
            cells.append(rf"\textbf{{{v:.1f}}}" if (v is not None and abs(v - bold) < 1e-9 and m == "beam")
                         else (f"{v:.1f}" if v is not None else "--"))
        L.append(f"{name} & " + " & ".join(cells) + rf" & {r['beam']['viol']:.2f} \\")
    L += [r"\midrule", r"Mean over contexts & " + " & ".join(f"{spread[m]['mean']:.1f}" for m in METHODS)
          + r" & \\",
          r"Range (max$-$min) & " + " & ".join(f"{spread[m]['range']:.1f}" for m in METHODS) + r" & \\",
          r"\bottomrule\end{tabular}", r"\end{table}"]
    (OUT / "table_prompt_sweep.tex").write_text("\n".join(L) + "\n")
    print("\n-> outputs/prompt_sweep_summary.json, outputs/table_prompt_sweep.tex")


if __name__ == "__main__":
    main()
