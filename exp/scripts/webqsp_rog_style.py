#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/webqsp_rog_style.py — RoG 风格路径规划基线 (R1#6/R3#6)

模拟 RoG 的 planning-then-grounding 范式 (不开微调):
  1) LLM 一次性规划: 问题 + 种子实体 + 子图可用关系 → 关系序列 (2-4 步)
  2) 确定性执行: 沿规划序列展开 (类似 RoG 的 path grounding)
  3) 终端实体中选答案: 优先类型匹配, 平局按确定性排序取首个
指标: exact (与 greedy/beam 同口径: 单一终端实体) 与 hit-in-set (诊断)。
"""
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agents"))

from agents.policies import cached_chat, _msg  # noqa: E402

data = json.loads((ROOT / "data" / "questions_webqsp.json").read_text())
g = json.loads((ROOT / "data" / "webqsp_graph.json").read_text())
cats = {n: t for n, t in g["ntype"].items()}
adj = defaultdict(list)
_rel_freq = defaultdict(int)
for h, r, t in g["triples"]:
    adj[h].append((r, t))
    _rel_freq[r] += 1
# 规划用的 schema 接口: 全子图最高频的 60 个关系 (可部署, 不用答案)
SCHEMA_RELS = [r for r, _ in
               sorted(_rel_freq.items(), key=lambda x: -x[1])[:60]]

SYS = (
    "You plan reasoning paths over a knowledge graph. Given a natural-"
    "language question, a seed entity, and available relation names, "
    "output the 3 most likely relation PATHS from the seed to the "
    "answer, each a sequence of two or three relations. Reply ONLY "
    "with JSON like {\"paths\": [[\"r1\",\"r2\"],[\"r1\",\"r2'\","
    "\"r3\"]]} using ONLY relations from the list.")


def run_one(q):
    # 2 跳邻域内可见的关系 (可部署的本地 schema 探索; RoG 微调学到的
    # 等价信息, 提示版以显式列表提供)
    one = {t for (_, t) in adj[q["start_id"]]}
    rels_1 = {r for (r, _) in adj[q["start_id"]]}
    rels_2 = {r for n in one for (r, _) in adj[n]}
    cand = sorted(rels_1 | (rels_2 - rels_1))[:150]
    user = (f"Question: {q['question']}\nSeed entity: {q['start']}\n"
            f"Available relations:\n" +
            "\n".join(f"- {r}" for r in cand))
    out = cached_chat(_msg(user, SYS), 0.0, max_tokens=200)
    n_calls = 1
    paths = []
    m = re.search(r"\{.*\}", out, re.S)
    if m:
        try:
            paths = [p for p in json.loads(m.group(0)).get("paths", [])
                     if isinstance(p, list)] or []
        except (json.JSONDecodeError, AttributeError, TypeError):
            paths = []
    paths = [p[:4] for p in paths[:5] if p]
    if not paths:
        paths = [seed_rels[:2]] if len(seed_rels) >= 2 else [seed_rels[:1]]
    # 确定性执行全部规划路径 (RoG 的 union grounding)
    frontier = set()
    for plan in paths:
        fr = {q["start_id"]}
        for r in plan:
            nxt = set()
            for n in fr:
                for (rr, t) in adj[n]:
                    if rr == r:
                        nxt.add(t)
            if nxt:
                fr = nxt
            else:
                break
        frontier |= fr
    typed = sorted(e for e in frontier if cats.get(e) == q["answer_type"])
    finals = typed if typed else sorted(frontier)
    pred = finals[0] if finals else q["start_id"]
    answers = set(q.get("answers", []))
    return {"qid": q["qid"], "n_paths": len(paths),
            "exact": pred in answers,
            "hit": bool(set(finals) & answers),
            "n_terminals": len(finals), "n_llm_calls": n_calls}


def main():
    os.environ.setdefault("HGPRM_PROVIDER", "local")
    qs = data["questions"]
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(run_one, qs)):
            results.append(r)
            if (i + 1) % 40 == 0:
                print(f"{i+1}/{len(qs)}", flush=True)
    n = len(results)
    ex = 100 * sum(r["exact"] for r in results) / n
    hi = 100 * sum(r["hit"] for r in results) / n
    print(f"RoG-style: exact={ex:.1f}% hit-in-set={hi:.1f}% n={n}")
    out = ROOT / "outputs" / os.environ.get(
        "HGPRM_ROG_OUT", "results_webqsp_rogstyle.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
