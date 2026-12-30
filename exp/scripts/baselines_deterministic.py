#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/baselines_deterministic.py — 确定性图搜索基线 (R2[6]/R3#1)

不调用任何 LLM, 只用基准规格中给定的信息 (起点, 关系程序, 答案类型):
  1. rc_enum  关系约束路径枚举 (constrained BFS/DFS — 两者终点集相同):
              frontier 逐步沿 rel_seq 扩展, 末端按 answer_type 过滤。
  2. bfs_type 无关系信息的分层 BFS: 深度 = hop 的所有节点, 按 answer_type 过滤。
指标: exact (终端集恰为金答案), hit (金答案在终端集内), 终端集大小分布。
全部确定性, 无需 GPU。
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.kg_env import load_all  # noqa: E402

data = json.loads((ROOT / "data" / "questions.json").read_text())
ents, cats, adj = load_all()


def rc_enum(q):
    """关系约束路径枚举: 终端集合。"""
    frontier = {q["start_id"]}
    for r in q["rel_seq"]:
        nxt = set()
        for n in frontier:
            for (rr, t) in adj[n]:
                if rr == r:
                    nxt.add(t)
        frontier = nxt
        if not frontier:
            break
    return frontier


def bfs_type(q):
    """无关系信息的分层 BFS: 深度 hop, 类型过滤。"""
    frontier = {q["start_id"]}
    seen = set(frontier)
    for _ in range(q["hop"]):
        nxt = set()
        for n in frontier:
            for (_, t) in adj[n]:
                if t not in seen:
                    seen.add(t)
                    nxt.add(t)
        frontier = nxt
    return frontier


def term_stats(terminals, q):
    typed = {e for e in terminals if cats.get(e) == q["answer_type"]}
    gold = q["answer_id"]
    return {
        "exact": typed == {gold},
        "hit": gold in typed,
        "n_typed": len(typed),
        "n_all": len(terminals),
    }


def main():
    rows = []
    for q in data["questions"]:
        rc = term_stats(rc_enum(q), q)
        bt = term_stats(bfs_type(q), q)
        rows.append({"qid": q["qid"], "hop": q["hop"],
                     "rc_enum": rc, "bfs_type": bt})

    out = ROOT / "outputs" / "results_deterministic.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    for m in ("rc_enum", "bfs_type"):
        ex = 100 * sum(r[m]["exact"] for r in rows) / len(rows)
        hi = 100 * sum(r[m]["hit"] for r in rows) / len(rows)
        sing = 100 * sum(r[m]["n_typed"] == 1 for r in rows) / len(rows)
        med = statistics.median(r[m]["n_typed"] for r in rows)
        mean = statistics.mean(r[m]["n_typed"] for r in rows)
        print(f"{m}: exact={ex:.1f}% hit={hi:.1f}% singleton={sing:.1f}% "
              f"typed-set median={med:.0f} mean={mean:.1f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
