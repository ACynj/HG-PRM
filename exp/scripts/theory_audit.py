#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/theory_audit.py — 理论命题的实证审计 (R2[2][4]/R3#2#4 回应)

A. Thm1 修正版的实证条件: 部署目标 J_deploy(τ)=R_T(τ)+Σr_sym 与真实回报
   R_T(τ) 的排序一致性 — 对所有 (正确, 错误) 轨迹对, 统计
   Σr_sym(正确) >= Σr_sym(错误) 的比例 (符号层排序与结果排序一致) 及平均间隔。
B. Prop2 修正版的残差率: 对同题中首个分歧步的 (正确轨迹动作, 错误轨迹动作),
   统计两者 symbolic_score 相等 (符号层不可区分, 残差) 的比例。
全部确定性图计算, 不调用 LLM。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.kg_env import load_all  # noqa: E402
from symbolic.checker import Schema  # noqa: E402
from agents.policies import symbolic_score  # noqa: E402

data = json.loads((ROOT / "data" / "questions.json").read_text())
ents, cats, adj = load_all()
ents_rev = {v: k for k, v in ents.items()}
schema = Schema(triples={tuple(t) for t in data["schema"]})

recs = [json.loads(l) for l in
        (ROOT / "outputs" / "results_main.jsonl").read_text().splitlines()]
recs = [r for r in recs if "error" not in r]


def sym_profile(q, actions):
    """轨迹的逐步 symbolic 分数 (确定性重算)。"""
    cur = q["start_id"]
    prof = []
    for i, a in enumerate(actions):
        prof.append(symbolic_score(q, schema, ents, cats, adj, cur,
                                   a["relation"], a.get("neighbor", ""),
                                   ents_rev, i))
        nid = ents_rev.get(a.get("neighbor", ""), -1)
        if any(rr == a["relation"] and t == nid for (rr, t) in adj[cur]):
            cur = nid
    return prof


# --- A: 排序一致性 ----------------------------------------------------------
per_q = defaultdict(list)
for r in recs:
    q = next(x for x in data["questions"] if x["qid"] == r["qid"])
    per_q[q["qid"]].append((r["correct"], r))

agree = disagree = tie = 0
margins = []
for qid, trajs in per_q.items():
    q = next(x for x in data["questions"] if x["qid"] == qid)
    sums = {}
    for (corr, r) in trajs:
        if r["method"] in sums:      # 同方法只取一次
            continue
        sums[r["method"]] = (corr, sum(sym_profile(q, r["actions"])))
    cors = [v for (c, v) in sums.values() if c]
    inco = [v for (c, v) in sums.values() if not c]
    for a in cors:
        for b in inco:
            if a > b:
                agree += 1
                margins.append(a - b)
            elif a < b:
                disagree += 1
                margins.append(a - b)
            else:
                tie += 1

# --- B: 首分歧步残差率 ------------------------------------------------------
resid = informative = 0
for qid, trajs in per_q.items():
    q = next(x for x in data["questions"] if x["qid"] == qid)
    seen = {}
    for (corr, r) in trajs:
        if r["method"] in seen:
            continue
        seen[r["method"]] = (corr, r["actions"])
    items = list(seen.values())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (c1, a1), (c2, a2) = items[i], items[j]
            if c1 == c2:
                continue
            acts_ok = a1 if c1 else a2
            acts_no = a2 if c1 else a1
            t = 0
            while (t < len(acts_ok) and t < len(acts_no)
                   and acts_ok[t].get("relation") == acts_no[t].get("relation")
                   and acts_ok[t].get("neighbor") == acts_no[t].get("neighbor")):
                t += 1
            if t >= len(acts_ok) or t >= len(acts_no):
                continue
            cur = q["start_id"]
            for k in range(t):
                nid = ents_rev.get(acts_ok[k].get("neighbor", ""), -1)
                if any(rr == acts_ok[k]["relation"] and tt == nid
                       for (rr, tt) in adj[cur]):
                    cur = nid
            s_ok = symbolic_score(q, schema, ents, cats, adj, cur,
                                  acts_ok[t]["relation"],
                                  acts_ok[t].get("neighbor", ""), ents_rev, t)
            s_no = symbolic_score(q, schema, ents, cats, adj, cur,
                                  acts_no[t]["relation"],
                                  acts_no[t].get("neighbor", ""), ents_rev, t)
            if s_ok == s_no:
                resid += 1
            else:
                informative += 1

n = agree + disagree + tie
print(f"A. symbolic-return vs outcome ordering over {n} correct/incorrect "
      f"trajectory pairs:")
print(f"   agree={agree} ({100*agree/n:.1f}%)  disagree={disagree} "
      f"({100*disagree/n:.1f}%)  tie={tie} ({100*tie/n:.1f}%)")
if margins:
    import statistics
    print(f"   mean margin={statistics.mean(margins):+.2f}  "
          f"min={min(margins):+.2f}  max={max(margins):+.2f}")
m2 = resid + informative
print(f"B. first-divergent correct/incorrect action pairs: {m2}")
print(f"   symbolic-informative (scores differ)={informative} "
      f"({100*informative/m2:.1f}%)")
print(f"   residual (identical scores)={resid} ({100*resid/m2:.1f}%)")
