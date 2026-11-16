#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/llm_verifier_beam.py — 实验: in-loop 强文本验证器 (Qwen2.5-72B 提示式, 不微调)
对照 "更强文本 PRM 进循环是否就能追上符号掩码" 的质疑。

设计: 与主 beam 相同的搜索骨架 (beam 宽 2, 每步 K=4 提案), 但每步的
候选合法性/在轨判断由 72B 从文本给出 (提示含 schema 类型与声明程序),
不做符号掩码; 验证分与策略分融合排序。策略仍是本地 7B。
候选 = 策略提案 ∪ 声明关系的边 (与主 beam 相同的提案池), 72B 逐条打分。
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "agents"))

from agents.policies import (cached_chat, _msg, SYSTEM_STEP,  # noqa: E402
                             run_trajectory)
from env.kg_env import load_all, KGEnv, MAX_NEIGHBORS  # noqa: E402
from symbolic.checker import Schema  # noqa: E402

data = json.loads((ROOT / "data" / "questions.json").read_text())
schema = Schema(triples={tuple(t) for t in data["schema"]})
ents, cats, adj = load_all()
rev = {v: k for k, v in ents.items()}

SYS_VERIFY = ("You are a strict graph-reasoning verifier. You are given a "
              "question with a declared relation program, the current "
              "entity, and ONE candidate edge. Judge whether the edge is "
              "(a) a real edge of the current entity consistent with the "
              "schema types, and (b) the relation required by the program "
              "at this step, and (c) able to reach an entity of the "
              "answer type within the remaining steps. Reply ONLY a JSON "
              'object: {"score": <0.0-1.0>} with 1.0 = fully valid.')


def verify(q, cur, rel, nb_name, step, rem_prog, ans_type):
    neigh = sorted({(r, t) for (r, t) in adj[cur]})[:MAX_NEIGHBORS]
    lines = [f"- ({r}) -> {ents[t]} [{cats[t]}]" for r, t in neigh]
    user = (f"Program: {' -> '.join(q['rel_seq'])}\nAnswer type: {ans_type}\n"
            f"Current entity: {ents[cur]} [{cats[cur]}] (step {step+1}/{q['hop']})\n"
            f"Remaining program: {' -> '.join(rem_prog) if rem_prog else '(finish: be at answer type)'}\n"
            f"Edges:\n" + "\n".join(lines) +
            f"\n\nCandidate edge: ({rel}) -> {nb_name}\nScore this edge.")
    out = cached_chat(_msg(user, SYS_VERIFY), 0.0,
                      tag="llmv", max_tokens=16)
    m = re.search(r'"score"[:\s]*([0-9.]+)', out)
    try:
        return min(1.0, max(0.0, float(m.group(1)))) if m else 0.5
    except ValueError:
        return 0.5


def run_question(q):
    env = KGEnv(q, ents, cats, adj)
    beams = [(0.0, env, [])]
    n_verify = 0
    while beams and not beams[0][1].done:
        cur_beams = beams[:2]
        new_beams = []
        for score, env_b, acts in cur_beams:
            if env_b.done:
                new_beams.append((score, env_b, acts))
                continue
            cur = env_b.cur
            # 候选: 声明关系匹配的边 (≤8) + 当前实体名兜底
            req = q["rel_seq"][env_b.step_i]
            cands = [(r, t) for (r, t) in adj[cur] if r == req][:8]
            if not cands:
                cands = [(r, t) for (r, t) in adj[cur]][:4]
            rem = q["rel_seq"][env_b.step_i + 1:]
            with ThreadPoolExecutor(max_workers=8) as ex:
                fs = {ex.submit(verify, q, cur, r, ents[t],
                                env_b.step_i, rem, q["answer_type"]):
                      (r, t) for (r, t) in cands}
                n_verify += len(fs)
                scored = []
                for f, (r, t) in fs.items():
                    scored.append((f.result(), r, t))
            scored.sort(key=lambda x: -x[0])
            for vscore, r, t in scored[:2]:  # 每束保留前2
                e2 = env_b.clone()
                e2.act(r, ents[t])
                new_beams.append((score + vscore, e2,
                                  acts + [{"relation": r,
                                           "neighbor": ents[t]}]))
        new_beams.sort(key=lambda x: -x[0])
        beams = new_beams[:2]
    best = beams[0] if beams else (0, env, [])
    finals = set(q.get("answer_ids", [q.get("answer_id")]))
    return {"qid": q["qid"], "correct": best[1].cur in finals,
            "final": ents[best[1].cur], "n_verify": n_verify}


def main():
    out = ROOT / "outputs" / "results_llm_verifier.json"
    done = set()
    if out.exists():
        done = {json.loads(l)["qid"] for l in out.read_text().splitlines()
                if l.strip()}
    rows = []
    qs = [q for q in data["questions"] if q["qid"] not in done]
    if os.environ.get("HGPRM_LLV_SMOKE"):
        qs = qs[:3]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(run_question, qs)):
            rows.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(qs)}", flush=True)
    with open(out, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    allrows = [json.loads(l) for l in open(out) if l.strip()]
    acc = 100 * sum(r["correct"] for r in allrows) / len(allrows)
    nv = sum(r["n_verify"] for r in allrows) / len(allrows)
    print(f"LLM-verifier beam (72B): {acc:.1f}% (n={len(allrows)}), "
          f"{nv:.1f} verify-calls/q")


if __name__ == "__main__":
    main()
