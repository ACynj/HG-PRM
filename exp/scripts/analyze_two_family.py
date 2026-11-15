#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/analyze_two_family.py — 5-seed union vs 3-run outcome 双族比较
逐题: u_q = union 各 seed 正确率均值; o_q = outcome 各 run 正确率均值
检验: (a) 逐 seed 配对精确 McNemar (对 outcome 原始 run), 合并 discordant 检验
      (b) 按题配对置换检验 (sign-flip, 10k 次) on d_q = u_q - o_q
      (c) 按题 bootstrap 95% CI (10k 重采样) on mean(d_q)
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N_PERM = 10000


def load(path):
    return [json.loads(l) for l in open(path)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n) * 2
    return min(1.0, p)


def main():
    rows = load(OUT / "results_dpo_seeds.jsonl")
    base_rows = load(OUT / "results_dpo.jsonl")

    fam = defaultdict(dict)  # family -> qid -> {seed -> correct}
    for r in rows:
        fam[r["model"]][r["qid"]] = r
    # 原始单次 runs (dpo_outcome, dpo_combined)
    orig = {}
    for r in base_rows:
        orig.setdefault(r["model"], {})[r["qid"]] = r

    union_seeds = sorted(m for m in fam if m.startswith("dpo_combined_s"))
    outcome_seeds = sorted(m for m in fam if m.startswith("dpo_outcome_s"))
    print(f"union runs:  {union_seeds} + original")
    print(f"outcome runs: {outcome_seeds} + original")

    qids = sorted(fam[union_seeds[0]])

    def stats(models):
        """返回逐题正确率矩阵 rows=models, cols=questions"""
        mat = []
        for m in models:
            mat.append([1 if fam[m][q]["correct"] else 0 for q in qids])
        return mat

    def split_acc(models, split):
        accs = {"all": [], "seen": [], "heldout": []}
        for m in models:
            rs = list(fam[m].values())
            seen = [r for r in rs if r["split_comp"] == "seen"]
            held = [r for r in rs if r["split_comp"] == "heldout"]
            accs["all"].append(100 * sum(r["correct"] for r in rs) / len(rs))
            accs["seen"].append(100 * sum(r["correct"] for r in seen) / len(seen))
            accs["heldout"].append(100 * sum(r["correct"] for r in held) / len(held))
        return accs

    def ms(vals):
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        return f"{mu:.1f}±{sd:.1f}"

    # ---- (1) mean±std ----
    for label, models in [("DPO-proc+out", union_seeds),
                          ("DPO-outcome", outcome_seeds)]:
        accs = split_acc(models, None)
        print(f"\n[{label}] ({len(models)} runs)")
        print(f"  All {ms(accs['all'])}  Seen {ms(accs['seen'])}  "
              f"Held {ms(accs['heldout'])}")

    # ---- (2) 逐 seed McNemar vs 原始 outcome run, 合并 ----
    print("\n[a] McNemar each union seed vs original outcome run")
    outcome_orig = orig["dpo_outcome"]
    tot_b = tot_c = 0
    for m in union_seeds:
        b = c = 0
        for q in qids:
            a_, o_ = fam[m][q]["correct"], outcome_orig[q]["correct"]
            if a_ and not o_:
                b += 1
            elif o_ and not a_:
                c += 1
        tot_b += b; tot_c += c
        print(f"  {m}: {b}/{c}  p={mcnemar_exact(b, c):.3f}")
    print(f"  pooled discordants: {tot_b}/{tot_c}  "
          f"p={mcnemar_exact(tot_b, tot_c):.4f}")

    # ---- (3) 逐题均值差的置换检验 + bootstrap (held-out & all) ----
    split_of = {q: fam[union_seeds[0]][q]["split_comp"] for q in qids}
    for subset in ["heldout", "all"]:
        qs = [q for q in qids if subset == "all" or split_of[q] == subset]
        d = []
        for q in qs:
            u = sum(fam[m][q]["correct"] for m in union_seeds) / len(union_seeds)
            o_runs = ([orig["dpo_outcome"][q]["correct"]] +
                      [fam[m][q]["correct"] for m in outcome_seeds])
            o = sum(o_runs) / len(o_runs)
            d.append(u - o)
        mean_d = sum(d) / len(d)
        rng = random.Random(0)
        # sign-flip 置换
        cnt = 0
        for _ in range(N_PERM):
            t = sum(x if rng.random() < 0.5 else -x for x in d) / len(d)
            if abs(t) >= abs(mean_d) - 1e-12:
                cnt += 1
        p_perm = (cnt + 1) / (N_PERM + 1)
        # bootstrap CI
        boots = []
        for _ in range(N_PERM):
            s = [d[rng.randrange(len(d))] for _ in range(len(d))]
            boots.append(100 * sum(s) / len(s))
        boots.sort()
        lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
        print(f"\n[b/c] [{subset}] meanΔ(union-outcome) = {100*mean_d:+.2f} pts "
              f"({len(qs)} q), permutation p = {p_perm:.4f}, "
              f"95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
