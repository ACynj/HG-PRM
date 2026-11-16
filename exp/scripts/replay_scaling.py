#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/replay_scaling.py — 从 LLM 缓存重放采样轨迹, 重算 Table 6 扩展曲线
SC@n / Verif-Rerank@n / AnyHit@n (n=1,2,4,8), 全 160 题, 零新增 API 调用。
"""
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "agents"))

os.environ.setdefault("SILICONFLOW_API_KEY",
                      dict(l.strip().split("=", 1) for l in
                           open(ROOT / ".env") if "=" in l
                           and "SILICONFLOW" in l).get(
                          "SILICONFLOW_API_KEY", ""))

from agents.policies import run_trajectory, symbolic_score  # noqa: E402
from env.kg_env import load_all  # noqa: E402
from symbolic.checker import Schema  # noqa: E402

data = json.loads((ROOT / "data" / "questions.json").read_text())
schema = Schema(triples={tuple(t) for t in data["schema"]})
questions = data["questions"]
ents, cats, adj = load_all()
ents_rev = {v: k for k, v in ents.items()}


def main():
    from concurrent.futures import ThreadPoolExecutor
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(replay_q, q): q for q in questions}
        for f in futs:
            rows.append(f.result())

    print(f"{'n':>2} {'SC@n':>6} {'VR@n':>6} {'AnyHit':>7}")
    for n in [1, 2, 4, 8]:
        sc = vr = ah = 0
        for r in rows:
            finals = r["finals"]          # 样本顺序
            scores = r["scores"]          # 符号分(部署式)
            corr = r["corrects"]
            fn = finals[:n]
            if not fn:
                continue
            top = Counter(fn).most_common(1)[0][0]
            if top == r["answer"]:
                sc += 1
            bi = max(range(n), key=lambda i: scores[i])
            if corr[bi]:
                vr += 1
            if any(corr[i] for i in range(n)):
                ah += 1
        print(f"{n:>2} {100*sc/len(rows):6.1f} {100*vr/len(rows):6.1f} "
              f"{100*ah/len(rows):7.1f}")


def replay_q(q):
    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_trajectory, q, ents, cats, adj, schema,
                          1.0, nonce=f"s{i}") for i in range(8)]
        results = [f.result() for f in futs]
    finals, corrects, scores, actions_all = [], [], [], []
    for (correct, actions, env) in results:
        finals.append(env.ents[env.cur])
        corrects.append(correct)
        actions_all.append(actions)
    # 与 policies.method_sampling 一致的部署式符号分
    for actions in actions_all:
        s = 0.0
        cur = q["start_id"]
        for j, a in enumerate(actions):
            s += symbolic_score(q, schema, ents, cats, adj, cur,
                                a["relation"], a.get("neighbor", ""),
                                ents_rev, j)
            nid = ents_rev.get(a.get("neighbor", ""), -1)
            if any(r == a["relation"] and t == nid for (r, t) in adj[cur]):
                cur = nid
        type_ok = 1.0 if cats.get(cur) == q["answer_type"] else 0.0
        scores.append(s / max(1, len(actions)) + type_ok)
    return {"qid": q["qid"], "finals": finals, "corrects": corrects,
            "scores": scores, "answer": q["answer"]}


if __name__ == "__main__":
    main()
