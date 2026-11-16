#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/audit_numbers.py — 投稿前全量数字审计: 从原始 jsonl 重算论文所有表格数字
"""
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def load(name):
    return [json.loads(l) for l in open(OUT / name)]


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)


def stats(rows):
    n = len(rows)
    return (100 * sum(r["correct"] for r in rows) / n,
            sum(r["type_violations"] for r in rows) / n,
            sum(r["dead_ends"] for r in rows) / n,
            sum(r["n_llm_calls"] for r in rows) / n)


def paired_mc(a, b):
    ra = {r["qid"]: r["correct"] for r in a}
    rb = {r["qid"]: r["correct"] for r in b}
    x = y = 0
    for q in ra:
        if q not in rb:
            continue
        if ra[q] and not rb[q]:
            x += 1
        elif rb[q] and not ra[q]:
            y += 1
    return x, y, mcn(x, y)


print("=" * 72)
print("【Table 2 主结果】claim → recomputed (Hits@1 / Viol/q / Dead/q / Calls/q)")
print("=" * 72)
main = load("results_main.jsonl")
by = defaultdict(list)
for r in main:
    by[r["method"]].append(r)
claims = {
    "greedy": "22.5 / 1.36 / 1.18 / 3.5",
    "sc": "20.4 / 1.45 / 0.99 / 27.8",
    "bon_verifier": "30.0 / 0.82 / 1.32 / 28.0",
    "tokbon": "51.9 / 1.37 / 0.81 / 28.0",
    "beam": "67.5 / 0.56 / 0.50 / 5.8",
    "beam_symonly": "63.8 / 0.59 / 0.38 / 5.8",
}
for m, cl in claims.items():
    a, v, d, c = stats(by[m])
    print(f"  {m:14s} claim [{cl}]  ->  "
          f"{a:.1f} / {v:.2f} / {d:.2f} / {c:.1f}")
# +HGNN 58.1 在哪个 method? 打印其余 beam 变体
for m in by:
    if m not in claims:
        a, v, d, c = stats(by[m])
        print(f"  ({m:12s} {a:.1f} / {v:.2f} / {d:.2f} / {c:.1f})")

print("\n【Schema-in-Prompt】claim 32.1 / 1.65 / -- / 3.5")
sp = load("results_schema_prompt.jsonl")
a, v, d, c = stats(sp)
print(f"  -> {a:.1f} / {v:.2f} / {d:.2f} / {c:.1f}")

print("\n【ToG & CoT-retry】claim ToG 5.6/2.98, CoT 1.3/3.39")
tc = load("results_tog_cot.jsonl")
tcm = defaultdict(list)
for r in tc:
    tcm[r["method"]].append(r)
for m, rs in tcm.items():
    a, v, d, c = stats(rs)
    print(f"  {m:12s} -> {a:.1f} / {v:.2f} / {d:.2f} / {c:.1f}")

print("\n" + "=" * 72)
print("【Table 位置控制】claim: beam 58.1 vs greedy 28.8, p=1.2e-9")
print("=" * 72)
rg = load("results_random_gold.jsonl")
rgm = defaultdict(list)
for r in rg:
    rgm[r["method"]].append(r)
for m, rs in rgm.items():
    a, v, d, c = stats(rs)
    print(f"  {m:14s} -> {a:.1f} / viol {v:.2f} / calls {c:.1f}")
if "beam" in rgm and "greedy" in rgm:
    x, y, p = paired_mc(rgm["beam"], rgm["greedy"])
    print(f"  McNemar beam vs greedy: {x}/{y} p={p:.2e}")

print("\n" + "=" * 72)
print("【Table 9 DPO】claim: base 35.6/39.8/23.8/1.32; SFT 64.4/67.8/54.8/0.64;")
print("  outcome(3) 78.0±2.0/83.9±1.4/61.1±3.7/0.46±.06;")
print("  process 51.9/51.7/52.4/0.49; union(5) 76.2±7.1/80.2±6.5/65.2±9.0/0.32±.03")
print("=" * 72)
dpo = load("results_dpo.jsonl")
seeds = load("results_dpo_seeds.jsonl")
dm = defaultdict(list)
for r in dpo:
    dm[r["model"]].append(r)
for r in seeds:
    dm[r["model"]].append(r)


def split_stats(rows):
    seen = [r for r in rows if r["split_comp"] == "seen"]
    held = [r for r in rows if r["split_comp"] == "heldout"]
    return (100 * sum(r["correct"] for r in rows) / len(rows),
            100 * sum(r["correct"] for r in seen) / len(seen),
            100 * sum(r["correct"] for r in held) / len(held),
            sum(r["type_violations"] for r in rows) / len(rows))


def ms(vals):
    mu = sum(vals) / len(vals)
    sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    return mu, sd


for label, models in [
        ("base", ["base"]), ("sft", ["sft"]),
        ("outcome x3", ["dpo_outcome", "dpo_outcome_s4", "dpo_outcome_s5"]),
        ("process", ["dpo_process"]),
        ("union x5", ["dpo_combined_s1", "dpo_combined_s2", "dpo_combined_s3",
                      "dpo_combined_s4", "dpo_combined_s5"])]:
    als, ses, hes, vis = [], [], [], []
    for m in models:
        a, s, h, v = split_stats(dm[m])
        als.append(a); ses.append(s); hes.append(h); vis.append(v)
    if len(models) == 1:
        print(f"  {label:10s} -> {als[0]:.1f} / {ses[0]:.1f} / {hes[0]:.1f}"
              f" / {vis[0]:.2f}")
    else:
        out = []
        for vals in (als, ses, hes, vis):
            mu, sd = ms(vals)
            out.append(f"{mu:.1f}±{sd:.1f}" if vals is not vis
                       else f"{mu:.2f}±{sd:.2f}")
        print(f"  {label:10s} -> {' / '.join(out)}")

print("\n【违规配对削减】claim: 每个配对比较 20-35%")
pairs = [("dpo_outcome_s4", "dpo_combined_s4"),
         ("dpo_outcome_s5", "dpo_combined_s5")]
for o, u in pairs:
    vo = sum(r["type_violations"] for r in dm[o]) / len(dm[o])
    vu = sum(r["type_violations"] for r in dm[u]) / len(dm[u])
    print(f"  {o} {vo:.2f} vs {u} {vu:.2f}  削减 {100*(vo-vu)/vo:.1f}%")
vo = sum(r["type_violations"] for r in dm["dpo_outcome"]) / len(dm["dpo_outcome"])
vus = [sum(r["type_violations"] for r in dm[f"dpo_combined_s{i}"]) /
       len(dm[f"dpo_combined_s{i}"]) for i in (1, 2, 3)]
vu = sum(vus) / 3
print(f"  dpo_outcome {vo:.2f} vs union(s1-3 avg) {vu:.2f}  "
      f"削减 {100*(vo-vu)/vo:.1f}%")

print("\n【held-out 4/5 为正 claim】(相对 outcome 3-run 均值 61.1)")
om = [split_stats(dm[m])[2] for m in
      ["dpo_outcome", "dpo_outcome_s4", "dpo_outcome_s5"]]
omean = sum(om) / 3
pos = sum(1 for i in (1, 2, 3, 4, 5)
          if split_stats(dm[f"dpo_combined_s{i}"])[2] > omean)
print(f"  outcome held mean = {omean:.1f}; union 5 runs 中 {pos}/5 高于它")

print("\n" + "=" * 72)
print("【跨域】claim: Aminer 92.2% 零违规; WebQSP n=157; qwen-plus +14.4 p=0.002")
print("=" * 72)
for f in ["results_aminer.jsonl", "results_dblp.jsonl", "results_webqsp.jsonl"]:
    rows = load(f)
    cm = defaultdict(list)
    for r in rows:
        cm[r["method"]].append(r)
    print(f"  --- {f} (n={len(next(iter(cm.values())))}) ---")
    for m, rs in cm.items():
        a = 100 * sum(r["correct"] for r in rs) / len(rs)
        v = sum(r["type_violations"] for r in rs) / len(rs)
        print(f"    {m:14s} {a:.1f}%  viol {v:.3f}")
qp = load("results_main_qwplus.jsonl")
qm = defaultdict(list)
for r in qp:
    qm[r["method"]].append(r)
for m, rs in qm.items():
    a = 100 * sum(r["correct"] for r in rs) / len(rs)
    print(f"  qwplus {m:14s} {a:.1f}%")
if "beam" in qm and "greedy" in qm:
    x, y, p = paired_mc(qm["beam"], qm["greedy"])
    print(f"  qwplus McNemar beam vs greedy: {x}/{y} p={p:.3f}")

print("\n【主对照显著性】claim: beam vs best deployable p<1e-17; "
      "beam vs tokbon p=1.6e-3")
x, y, p = paired_mc(by["beam"], by["greedy"])
print(f"  beam vs greedy: {x}/{y} p={p:.2e}")
x, y, p = paired_mc(by["beam"], by["tokbon"])
print(f"  beam vs tokbon: {x}/{y} p={p:.2e}")
x, y, p = paired_mc(by["beam"], by["bon_verifier"])
print(f"  beam vs bon_verifier: {x}/{y} p={p:.2e}")

print("\n【正文其他】greedy viol 1.36 dead 1.18; base→DPO 范围 51.9-81.2")
print(f"  sc viol recompute: {sum(r['type_violations'] for r in by['sc'])/len(by['sc']):.2f}")
