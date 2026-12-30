#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/make_table_trainscale.py — 审稿 R1-5: 由 outputs/training_scale_summary.json 生成
论文表格 tab:trainscale (训练规模 + on-policy GRPO), 行内容全部由数据生成, 不手抄数字.
输出 outputs/table_trainscale.tex (整段 table 环境, 直接粘进 main.tex / main_marked.tex).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

PAIRS = {("dpo_small_641", "outcome"): "269", ("dpo_small_641", "process"): "372", ("dpo_small_641", "combined"): "641",
         ("dpo_big", "outcome"): "2{,}089", ("dpo_big", "process"): "3{,}256", ("dpo_big", "combined"): "5{,}345",
         ("grpo", "outcome"): "on-policy", ("grpo", "process"): "on-policy", ("grpo", "mixed"): "on-policy"}
NAME = {"outcome": "DPO-outcome", "process": "DPO-process", "combined": "DPO-process+outcome"}
GNAME = {"outcome": "GRPO-outcome", "process": "GRPO-process", "mixed": "GRPO-mixed"}
KEYS = ["all", "seen", "held", "viol"]


def cell(mean, std, dec, best):
    s = f"{mean:.{dec}f}"
    if best:
        s = "\\textbf{" + s + "}"
    return s + "{\\scriptsize$\\pm$" + f"{std:.{dec}f}" + "}"


def main():
    S = json.loads((OUT / "training_scale_summary.json").read_text())
    rows = []  # (group, label, pairs, values{key:(mean,std)}, n)
    for grp, label, names in [("dpo_small_641", NAME, None), ("dpo_big", NAME, None),
                              ("grpo", GNAME, ["outcome", "process", "mixed"])]:
        for v in (names or ["outcome", "process", "combined"]):
            d = S.get(grp, {}).get(v)
            if not d or d.get("n_runs", 0) == 0:
                continue
            rows.append((grp, label[v], PAIRS[(grp, v)], {k: d[k] for k in KEYS}, d["n_runs"]))
    # 每列 (All/Seen/Held 高者为优; Viol 低者为优) 的最优均值加粗
    best = {k: (max if k != "viol" else min)(r[3][k][0] for r in rows) for k in KEYS}
    lines = []
    prev = None
    for grp, lab, pairs, val, n in rows:
        if prev is not None and grp != prev:
            lines.append("\\midrule")
        prev = grp
        cells = [cell(*val["all"], 1, val["all"][0] == best["all"]), cell(*val["seen"], 1, val["seen"][0] == best["seen"]),
                 cell(*val["held"], 1, val["held"][0] == best["held"]), cell(*val["viol"], 2, val["viol"][0] == best["viol"])]
        lines.append(f"{lab} & {pairs} & {n} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    tex = f"""\\begin{{table}}[t]\\centering
\\caption{{Training scale and on-policy RL on UMLS (greedy rollouts, local Qwen2.5-7B, 160 questions; trained on seen-composition questions only). Cells are mean$\\pm$std over $n$ training runs with different seeds; ``Pairs'' is the number of preference pairs per variant. The first block repeats Table~\\ref{{tab:dpo}} (641 pairs from the 118 seen questions); the second block uses 1{{,}}536 additional seen-composition questions; the third trains on-policy with GRPO on the 118 seen questions using the symbolic reward (outcome: final correctness; process: \\method{{}} score; mixed: their sum). Base (no fine-tuning) reaches 35.6\\% with 1.32 violations per question. Best mean per column in bold.}}
\\label{{tab:trainscale}}
\\begin{{tabular}}{{lcccccc}}\\toprule
Model & Pairs & $n$ & All & Seen & Held-out & Viol./q \\\\ \\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (OUT / "table_trainscale.tex").write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
