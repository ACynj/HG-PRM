#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/new_baselines_2026.py — 2025-2026 范式的两个新基线 (编辑要求补最新方法)

基线 1: ReAct agent (Yao et al., ICLR 2023; 2025-2026 agent 论文的标准对照)
  每步: Thought (推理当前状态) → Action (选边) → Observation (执行结果)
  这是比 greedy 更强的 text-only 基线: LLM 在选择前显式推理.

基线 2: Self-Verify-Retry (SVR) — 灵感来源:
  - Corrective RAG (Yan et al., 2024)
  - Reasoning-guided structured planning (Shen & Shi, IP&M 2026)
  执行完整路径后, LLM 自检每步是否在轨; 发现问题则从该步重试.
  测试 "LLM-as-own-verifier" 范式 vs 我们的图即验证器.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agents"))

from agents.policies import cached_chat, _msg, SYSTEM_STEP  # noqa: E402
from env.kg_env import load_all, KGEnv  # noqa: E402

data = json.loads((ROOT / "data" / "questions.json").read_text())
ents, cats, adj = load_all()
rev = {v: k for k, v in ents.items()}

SYS_REACT = (
    "You are a graph reasoning agent using the ReAct paradigm. At each "
    "step, first THINK about your current position and what relation "
    "you should follow next, then ACT by choosing one edge. Format:\n"
    "Thought: <your reasoning about the current state>\n"
    'Action: {"relation": "<relation>", "neighbor": "<entity name>"}')

SYS_SVR = (
    "You are a graph reasoning verifier. Given a question, a relation "
    "program, and a partial trajectory, judge whether the LAST step "
    "followed the program and is heading toward the answer. Reply ONLY:\n"
    '{"verdict": "correct"|"incorrect", "reason": "<one sentence>"}')


def react_step(q, cur, step, history):
    """ReAct: 一步 Thought + Action"""
    neigh = sorted({(r, t) for (r, t) in adj[cur]})[:40]
    lines = [f"- ({r}) -> {ents[t]} [{cats[t]}]" for r, t in neigh]
    user = (
        f"Question: Start at '{q['start']}'. Follow these relations in "
        f"order: {' -> '.join(q['rel_seq'])}. The final entity should "
        f"be of type '{q['answer_type']}'.\n"
        f"You are at: {ents[cur]} [{cats[cur]}] "
        f"(step {step+1}/{q['hop']})\n")
    if history:
        user += "Previous steps:\n" + "\n".join(history) + "\n"
    user += "Available edges:\n" + "\n".join(lines)
    out = cached_chat(_msg(user, SYS_REACT), 0.0, max_tokens=200)
    m = re.search(r'"relation"\s*:\s*"([^"]*)"\s*,\s*"neighbor"\s*:\s*"([^"]*)"', out)
    if not m:
        return None, out
    return (m.group(1), m.group(2)), out


def run_react(q):
    env = KGEnv(q, ents, cats, adj)
    actions = []
    history = []
    n_calls = 0
    while not env.done:
        pair, raw = react_step(q, env.cur, env.step_i, history)
        n_calls += 1
        if pair is None:
            # 解析失败: fallback 取第一条合法边
            neigh = sorted({(r, t) for (r, t) in adj[env.cur]})
            pair = (neigh[0][0], ents[neigh[0][1]]) if neigh else ("", "")
        rel, nb = pair
        rec = env.act(rel, nb)
        actions.append(rec)
        history.append(f"  Step {env.step_i}: {rel} -> {nb} "
                       f"({'ok' if rec['valid'] else 'INVALID'})")
    from env.kg_env import diagnose_trajectory
    diag = diagnose_trajectory(q, adj, ents, cats, actions)
    return {"correct": env.answer_correct, "actions": actions,
            "type_violations": diag["type_violations"],
            "dead_ends": diag["dead_ends"], "n_llm_calls": n_calls}


def svr_verify(q, actions_upto, step):
    """Self-verify: 检查第 step 步是否在轨"""
    user = (f"Program: {' -> '.join(q['rel_seq'])}\n"
            f"Answer type: {q['answer_type']}\n"
            f"Trajectory so far:\n")
    for i, (rel, nb) in enumerate(actions_upto):
        user += f"  Step {i+1}: {rel} -> {nb}\n"
    user += f"\nWas step {step+1} correct per the program?"
    out = cached_chat(_msg(user, SYS_SVR), 0.0, max_tokens=60)
    return '"correct"' in out.lower() and '"incorrect"' not in out.lower()


def run_svr(q):
    """Self-Verify-Retry: greedy 执行 → 自检 → 出错回退重试 (≤2 轮)"""
    for attempt in range(3):
        env = KGEnv(q, ents, cats, adj)
        actions = []
        n_calls = 0
        fail_step = None
        while not env.done:
            # 与 greedy 相同的选边提示
            neigh = sorted({(r, t) for (r, t) in adj[env.cur]})[:40]
            lines = [f"- ({r}) -> {ents[t]} [{cats[t]}]" for r, t in neigh]
            user = (f"Question: Start at '{q['start']}'. Follow: "
                    f"{' -> '.join(q['rel_seq'])}. Answer type: "
                    f"'{q['answer_type']}'.\n"
                    f"You are at: {ents[env.cur]} (step {env.step_i+1})"
                    f"\nAvailable edges:\n" + "\n".join(lines))
            out = cached_chat(_msg(user, SYSTEM_STEP), 0.0, max_tokens=100)
            n_calls += 1
            m = re.search(r'"relation"\s*:\s*"([^"]*)"\s*,\s*"neighbor"\s*:\s*"([^"]*)"', out)
            if m:
                rel, nb = m.group(1), m.group(2)
            else:
                neigh2 = sorted({(r, t) for (r, t) in adj[env.cur]})
                if neigh2:
                    rel, nb = neigh2[0][0], ents[neigh2[0][1]]
                else:
                    rel, nb = "", ""
            env.act(rel, nb)
            actions.append({"relation": rel, "neighbor": nb})
        # 自检每步
        action_pairs = [(a["relation"], a["neighbor"]) for a in actions]
        for si in range(len(action_pairs)):
            n_calls += 1
            if not svr_verify(q, action_pairs[:si+1], si):
                fail_step = si
                break
        if fail_step is None or attempt == 2:
            # 全对或重试耗尽
            break
        # 如果有失败步, 下一轮从头重跑 (简化: LLM 看到不同候选顺序无意义
        # 因为确定性, 故只在 fail_step 换一条边: 跳过原选边)
        # 实际实现: 依赖 LLM 的温度=0, 重试时在同一状态给出替代选择
        # 这里通过截断 actions 到 fail_step 并标记重试
        actions = actions[:fail_step]  # 截断
        # 在失败步用排序邻居中的不同边
        cur = q["start_id"]
        for a in actions:
            nid = rev.get(a["neighbor"], -1)
            if any(r == a["relation"] and t == nid for r, t in adj[cur]):
                cur = nid
        neigh = sorted({(r, t) for (r, t) in adj[cur]})[:40]
        used = {(a["relation"], a["neighbor"]) for a in actions}
        # 选一个没用过的
        for r, t in neigh:
            if (r, ents[t]) not in used:
                env = KGEnv(q, ents, cats, adj)
                for a in actions:
                    env.act(a["relation"], a["neighbor"])
                env.act(r, ents[t])
                actions.append({"relation": r, "neighbor": ents[t]})
                while not env.done:
                    neigh2 = sorted({(r2, t2) for (r2, t2) in adj[env.cur]})[:40]
                    lines2 = [f"- ({r2}) -> {ents[t2]}" for r2, t2 in neigh2]
                    user2 = (f"Question: Start at '{q['start']}'. Follow: "
                             f"{' -> '.join(q['rel_seq'])}.\n"
                             f"You are at: {ents[env.cur]} "
                             f"(step {env.step_i+1})\n"
                             f"Available edges:\n" + "\n".join(lines2))
                    out2 = cached_chat(_msg(user2, SYSTEM_STEP), 0.0,
                                       max_tokens=100)
                    m2 = re.search(r'"relation"\s*:\s*"([^"]*)"\s*,\s*"neighbor"\s*:\s*"([^"]*)"', out2)
                    if m2:
                        env.act(m2.group(1), m2.group(2))
                        actions.append({"relation": m2.group(1),
                                        "neighbor": m2.group(2)})
                    else:
                        break
                break
    from env.kg_env import diagnose_trajectory
    diag = diagnose_trajectory(q, adj, ents, cats, actions)
    return {"correct": env.answer_correct, "actions": actions,
            "type_violations": diag["type_violations"],
            "dead_ends": diag["dead_ends"], "n_llm_calls": n_calls}


def main():
    os.environ.setdefault("HGPRM_PROVIDER", "local")
    from concurrent.futures import ThreadPoolExecutor
    questions = data["questions"]
    results = {"react": [], "svr": []}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_react, q): q for q in questions}
        for i, f in enumerate(futs):
            r = f.result()
            r["qid"] = questions[i]["qid"]
            r["hop"] = questions[i]["hop"]
            results["react"].append(r)
            if (i+1) % 20 == 0:
                print(f"ReAct: {i+1}/160", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_svr, q): q for q in questions}
        for i, f in enumerate(futs):
            r = f.result()
            r["qid"] = questions[i]["qid"]
            r["hop"] = questions[i]["hop"]
            results["svr"].append(r)
            if (i+1) % 20 == 0:
                print(f"SVR: {i+1}/160", flush=True)
    for m, rs in results.items():
        n = len(rs)
        acc = 100 * sum(r["correct"] for r in rs) / n
        viol = sum(r["type_violations"] for r in rs) / n
        calls = sum(r["n_llm_calls"] for r in rs) / n
        print(f"{m}: acc={acc:.1f}% viol={viol:.2f} calls={calls:.1f}")
    out = ROOT / "outputs" / os.environ.get(
        "HGPRM_BASELINE_OUT", "results_new_baselines.json")
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
