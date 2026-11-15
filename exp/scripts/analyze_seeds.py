#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/analyze_seeds.py — 3-seed DPO 统计: mean±std + 逐 seed McNemar vs DPO-outcome
输出可直接回填论文的数字。
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def mcnemar_exact(b, c):
    """双尾精确二项检验; b=只A对, c=只B对"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2
    return min(1.0, p)


def load(path):
    return [json.loads(l) for l in open(path)]


def main():
    rows = load(OUT / "results_dpo_seeds.jsonl")
    seeds = defaultdict(dict)
    for r in rows:
        seeds[r["model"]][r["qid"]] = r
    names = sorted(seeds)
    print(f"seeds present: {names}\n")

    # ---- mean±std ----
    def stat(fn):
        vals = [fn(seeds[m]) for m in names]
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 \
            if len(vals) > 1 else 0.0
        return mu, sd

    def acc(rs):
        return 100 * sum(r["correct"] for r in rs.values()) / len(rs)

    def acc_split(rs, sp):
        sel = [r for r in rs.values() if r["split_comp"] == sp]
        return 100 * sum(r["correct"] for r in sel) / len(sel)

    def viol(rs):
        return sum(r["type_violations"] for r in rs.values()) / len(rs)

    print("=== 3-seed mean±std (DPO-process+outcome) ===")
    for label, fn in [("All", acc), ("Seen", lambda r: acc_split(r, "seen")),
                      ("Held-out", lambda r: acc_split(r, "heldout")),
                      ("Viol/q", viol)]:
        mu, sd = stat(fn)
        unit = "" if label == "Viol/q" else "\\%"
        print(f"  {label:8s} {mu:5.1f} ± {sd:.1f}{unit}")

    # ---- 逐 seed 明细 ----
    print("\n=== per-seed detail ===")
    for m in names:
        rs = seeds[m]
        print(f"  {m:20s} All {acc(rs):5.1f}  seen {acc_split(rs,'seen'):5.1f}"
              f"  held {acc_split(rs,'heldout'):5.1f}  viol {viol(rs):.2f}")

    # ---- McNemar vs DPO-outcome (单次 run, 按 qid 配对) ----
    base_rows = load(OUT / "results_dpo.jsonl")
    outcome = {r["qid"]: r for r in base_rows if r["model"] == "dpo_outcome"}
    if outcome:
        print("\n=== McNemar exact: each seed vs DPO-outcome (paired by qid) ===")
        for m in names:
            b = c = 0
            for qid, r in seeds[m].items():
                if qid not in outcome:
                    continue
                a, o = r["correct"], outcome[qid]["correct"]
                if a and not o:
                    b += 1
                elif o and not a:
                    c += 1
            p = mcnemar_exact(b, c)
            print(f"  {m}: discordant {b}/{c}, p = {p:.4g}")

    # ---- seed 间两两一致性 (kappa-ish) ----
    print("\n=== pairwise agreement between seeds (all 160) ===")
    for a, b_ in combinations(names, 2):
        both = set(seeds[a]) & set(seeds[b_])
        agree = sum(seeds[a][q]["correct"] == seeds[b_][q]["correct"]
                    for q in both)
        print(f"  {a} vs {b_}: {agree}/{len(both)} = {100*agree/len(both):.1f}%")


if __name__ == "__main__":
    main()
