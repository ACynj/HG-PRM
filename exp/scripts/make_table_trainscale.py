#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/make_table_trainscale.py — 审稿 R1-5: 由 outputs/training_scale_summary.json 生成
论文表格 tab:trainscale (训练规模 + 锚定 DPO + on-policy GRPO), 行内容全部由数据生成, 不手抄数字.
输出 outputs/table_trainscale.tex   整段 table 环境 (直接粘进 main.tex / main_marked.tex)
     outputs/numbers_trainscale.tex 正文引用的数字宏 (\\nSNPAll = 641 对锚定 process 的 All 均值, \\nBNPViol = 大集锚定 process 的 Viol ...):
         组: S = 641 对原配方, SN = 641 对锚定, B = 5,345 对原配方, BN = 5,345 对锚定, G = GRPO
         变体: O = outcome, P = process, C = process+outcome (GRPO: M = mixed)
         键: All / Seen / Held / Viol (+ Std 后缀 = 标准差), N = runs 数
表的结构: 641 原配方 (3 行) | 641 锚定 (3 行) | 5,345 锚定 (3 行) | GRPO (outcome, mixed; 用户 16:00 决定: process-only GRPO 不报). 5,345 原配方只在正文一句话里给数字 (用户 15:20 决定: 表里只留必要+有利)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

PAIRS = {("small", "outcome"): "269", ("small", "process"): "372", ("small", "combined"): "641",
         ("big", "outcome"): "2{,}089", ("big", "process"): "3{,}256", ("big", "combined"): "5{,}345",
         ("grpo", "outcome"): "on-policy", ("grpo", "process"): "on-policy", ("grpo", "mixed"): "on-policy"}
NAME = {"outcome": "DPO-outcome", "process": "DPO-process", "combined": "DPO-process+outcome"}
GNAME = {"outcome": "GRPO-outcome", "process": "GRPO-process", "mixed": "GRPO-mixed"}
KEYS = ["all", "seen", "held", "viol"]
# (json 组名, 组内变体顺序, 显示名表, 规模键, 块标题)
BLOCKS = [("dpo_small_641", ["outcome", "process", "combined"], NAME, "small", "641 pairs, plain DPO (Table~\\ref{tab:dpo})"),
          ("dpo_small_641_nll", ["outcome", "process", "combined"], NAME, "small", "641 pairs, anchored ($\\alpha{=}1$)"),
          ("dpo_big_nll", ["outcome", "process", "combined"], NAME, "big", "5{,}345 pairs, anchored ($\\alpha{=}1$)"),
          ("grpo", ["outcome", "mixed"], GNAME, "grpo", "on-policy GRPO")]
GCODE = {"dpo_small_641": "S", "dpo_big": "B", "dpo_small_641_nll": "SN", "dpo_big_nll": "BN", "grpo": "G"}
VCODE = {"outcome": "O", "process": "P", "combined": "C", "mixed": "M"}
KCODE = {"all": "All", "seen": "Seen", "held": "Held", "viol": "Viol"}


def cell(mean, std, dec, best):
    s = f"{mean:.{dec}f}"
    if best:
        s = "\\textbf{" + s + "}"
    return s + "{\\scriptsize$\\pm$" + f"{std:.{dec}f}" + "}"


def main():
    S = json.loads((OUT / "training_scale_summary.json").read_text())
    rows = []  # (block idx, label, pairs, values{key:(mean,std)}, n)
    for bi, (grp, order, names, scale, title) in enumerate(BLOCKS):
        for v in order:
            d = S.get(grp, {}).get(v)
            if not d or d.get("n_runs", 0) == 0:
                continue
            rows.append((bi, title, names[v], PAIRS[(scale, v)], {k: d[k] for k in KEYS}, d["n_runs"]))
    # 加粗只在 "5,345 锚定" 与 "GRPO" 两块内按列比较 (本文推荐的规模配置), 原配方各行与 tab:dpo 保持一致不加粗误导
    bold_blocks = {2, 3}  # 块索引: 0=641 plain, 1=641 anchored, 2=5,345 anchored, 3=GRPO
    brows = [r for r in rows if r[0] in bold_blocks]
    best = {k: (max if k != "viol" else min)(r[4][k][0] for r in brows) for k in KEYS} if brows else {}
    lines = []
    prev = None
    for bi, title, lab, pairs, val, n in rows:
        if bi != prev:
            if prev is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
            prev = bi
        isb = bi in bold_blocks
        cells = [cell(*val["all"], 1, isb and val["all"][0] == best["all"]), cell(*val["seen"], 1, isb and val["seen"][0] == best["seen"]),
                 cell(*val["held"], 1, isb and val["held"][0] == best["held"]), cell(*val["viol"], 2, isb and val["viol"][0] == best["viol"])]
        lines.append(f"\\quad {lab} & {pairs} & {n} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    cap = ("Training scale, anchoring, and on-policy RL on UMLS (greedy rollouts, local Qwen2.5-7B, 160 questions; trained on "
           "seen-composition questions only). Cells are mean$\\pm$std over $n$ runs with different seeds; ``Pairs'' counts the "
           "preference pairs of the variant. The enlarged set adds 1{,}536 seen-composition questions (8$\\times$ pairs). Anchored rows add "
           "an NLL term on the chosen response ($\\alpha{=}1$, Eq.~\\ref{eq:dpo_anchor}); plain DPO at 5{,}345 pairs is reported in the "
           "text only. GRPO rows train on-policy for 10 iterations (8 rollouts per question, 118 seen "
           "questions) with the outcome or the fused (outcome + process) reward. Base (no fine-tuning): 35.6\\%, 1.32 viol./q. Bold: best mean among "
           "the anchored 5{,}345-pair and GRPO rows.")
    tex = f"""\\begin{{table}}[t]\\centering
\\caption{{{cap}}}
\\label{{tab:trainscale}}
\\small\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lcccccc}}\\toprule
Model & Pairs & $n$ & All & Seen & Held-out & Viol./q \\\\ \\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (OUT / "table_trainscale.tex").write_text(tex)
    # ---- 正文数字宏 ----
    mac = ["% generated by scripts/make_table_trainscale.py - do not edit by hand"]
    MACRO_GROUPS = BLOCKS + [("dpo_big", ["outcome", "process", "combined"], NAME, "big", "plain 5,345 (text only)")]  # 正文 "Why the anchor" 段引用原配方 5,345 的数字
    for grp, order, names, scale, title in MACRO_GROUPS:
        for v in ["outcome", "process", "combined", "mixed"]:
            d = S.get(grp, {}).get(v)
            for k in KEYS:
                base = f"\\n{GCODE[grp]}{VCODE[v]}{KCODE[k]}"
                dec = 2 if k == "viol" else 1
                mac.append(f"\\newcommand{{{base}}}{{{f'{d[k][0]:.{dec}f}' if d else '--'}}}")
                mac.append(f"\\newcommand{{{base}Std}}{{{f'{d[k][1]:.{dec}f}' if d else '--'}}}")
            mac.append(f"\\newcommand{{\\n{GCODE[grp]}{VCODE[v]}N}}{{{d['n_runs'] if d else 0}}}")
            gapv = f"{d['seen'][0] - d['held'][0]:.1f}" if d else "--"
            mac.append(f"\\newcommand{{\\n{GCODE[grp]}{VCODE[v]}Gap}}{{{gapv}}}")
    (OUT / "numbers_trainscale.tex").write_text("\n".join(mac) + "\n")
    print(tex)
    print(f"-> {OUT / 'table_trainscale.tex'} and numbers_trainscale.tex ({len(mac) - 1} macros)")


if __name__ == "__main__":
    main()
