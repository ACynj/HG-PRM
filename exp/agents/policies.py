#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agents/policies.py — 四种方法策略 + 带磁盘缓存的 LLM 调用

方法:
  greedy    逐步贪心: LLM 每步选一条最优边 (outcome 无过程监督的缩影)
  sc        Self-Consistency: 采样 N 条完整轨迹, 终点多数投票
  tokbon    Token-overlap BoN (Kansal&Jha 式词面奖励, 注意: 用到黄金路径=oracle 参照)
  beam      本文方法: LLM 提议 K 候选 + 符号检查器(C1/C2/C3)融合打分, 保 top-b

公平性: beam 的 C1/C2/C3 全部只用 (问题文本, schema, 期望答案类型), 不用黄金答案。
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.kg_env import KGEnv, MAX_NEIGHBORS  # noqa: E402
from symbolic.checker import Schema  # noqa: E402

CACHE_DIR = ROOT / "outputs" / "llm_cache"


def stable_hash(s) -> int:
    """跨进程稳定的确定性哈希(替代 Python 进程加盐的 hash())。"""
    import hashlib
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)

CACHE_DIR.mkdir(parents=True, exist_ok=True)
_cache_lock = threading.Lock()

# ---------------------------------------------------------------------------
# 带缓存的 LLM 调用
# ---------------------------------------------------------------------------
_client = None


def get_llm():
    global _client
    if _client is None:
        import os
        provider = os.environ.get("HGPRM_PROVIDER", "siliconflow")
        model = os.environ.get("HGPRM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        from agents.api_llm import get_client
        _client = get_client(provider, model=model)
    return _client


def cached_chat(messages, temperature, max_tokens=512, tag=""):
    import os
    model = os.environ.get("HGPRM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    payload = {"m": messages, "t": temperature, "k": max_tokens, "g": tag}
    if model != "Qwen/Qwen2.5-7B-Instruct":
        payload["mod"] = model   # 仅非默认模型进键 → 与7B缓存完全隔离
    key = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    path = CACHE_DIR / f"{key}.json"
    with _cache_lock:
        if path.exists():
            return json.loads(path.read_text())["out"]
    import time as _time
    for _attempt in range(4):
        try:
            out = get_llm().chat(messages, temperature=temperature,
                                 max_tokens=max_tokens)
            break
        except Exception as _e:
            if _attempt == 3 or "429" not in str(_e) and "503" not in str(_e):
                raise
            _time.sleep(2 ** _attempt * 3)
    with _cache_lock:
        path.write_text(json.dumps({"out": out}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------------------
# JSON 解析
# ---------------------------------------------------------------------------
def parse_json_blocks(text: str):
    """尽力从 LLM 输出抽取 JSON 对象列表。"""
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            objs.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            pass
    return objs


SYSTEM_STEP = (
    "You are a precise graph reasoner executing a fixed relation sequence. "
    "Given the current entity and its available edges, choose the single best "
    "edge to follow. Reply with ONLY one JSON object: "
    '{"relation": "<relation>", "neighbor": "<entity name>"} '
    "Copy names EXACTLY as given."
)

SYSTEM_PROPOSE = (
    "You are a precise graph reasoner. Given the current entity and its "
    "available edges, propose the top candidate edges for the next step, best "
    "first. Reply with ONLY a JSON array of objects: "
    '[{"relation": "...", "neighbor": "...", "score": 0.0-1.0}, ...] '
    "up to 4 items. Copy names EXACTLY as given."
)


# ---- 提示词变体 (审稿 R4-5 扫描): 指令改写 ins2 / ins3 ---------------------
SYSTEM_STEP_ALT = {
    "ins2": ("You are navigating a knowledge graph by following a pre-specified "
             "sequence of relations, one edge per step. At each step you see the "
             "current entity and its outgoing edges; decide which single edge to "
             "take next. Answer with exactly one JSON object and nothing else: "
             '{"relation": "<relation>", "neighbor": "<entity name>"} '
             "Copy both strings exactly as they appear in the edge list."),
    "ins3": ("Act as a careful graph-traversal agent. At every step, choose one "
             "outgoing edge of the current node so that the required relation "
             "order is respected. Output only a single JSON line of the form "
             '{"relation": ..., "neighbor": ...} '
             "with no explanation and no extra keys; copy relation and neighbor "
             "names verbatim from the available edges."),
    "ins4": ("Task: walk through a knowledge graph along a given, ordered list of relations, "
             "one edge at a time. You are shown the current node and every edge leaving it. "
             "Pick the one edge that best continues the required relation order and return it as "
             "one JSON object with the keys relation and neighbor. Copy the relation and the "
             "neighbor name character-for-character from the edge list (do not add anything)."),
}
SYSTEM_PROPOSE_ALT = {
    "ins2": ("You are navigating a knowledge graph by following a pre-specified "
             "sequence of relations. Given the current entity and its outgoing "
             "edges, list the most promising edges for the next step, best first. "
             "Answer with only a JSON array (at most 4 objects): "
             '[{"relation": "...", "neighbor": "...", "score": 0.0-1.0}, ...] '
             "Copy names exactly as given."),
    "ins3": ("Act as a careful graph-traversal agent. From the current node's "
             "outgoing edges, rank the best next moves for the required relation "
             "order. Return only a JSON array (max 4 items) of "
             '{"relation": ..., "neighbor": ..., "score": ...} '
             "with verbatim names and no commentary."),
    "ins4": ("Task: walk through a knowledge graph along a given, ordered list of relations. "
             "From the current node's outgoing edges, list the best next moves in decreasing "
             "order of promise (at most 4). Return one JSON array of objects with keys relation, "
             "neighbor and score. Copy relation and neighbor names character-for-character from "
             "the edge list (do not add anything)."),
}


def _sys_prompts():
    """返回 (step_system, propose_system), 按 HGPRM_PROMPT_VARIANT 选择改写版本。"""
    import os
    v = set(os.environ.get("HGPRM_PROMPT_VARIANT", "").split("+"))
    step, prop = SYSTEM_STEP, SYSTEM_PROPOSE
    for k in v:
        step = SYSTEM_STEP_ALT.get(k, step)
        prop = SYSTEM_PROPOSE_ALT.get(k, prop)
    return step, prop


def _msg(obs, system):
    return [{"role": "system", "content": system},
            {"role": "user", "content": obs}]


# ---------------------------------------------------------------------------
# 逐步贪心 / 采样轨迹
# ---------------------------------------------------------------------------
def run_trajectory(question, ents, cats, adj, schema: Schema, temperature,
                   nonce=""):
    """跑一条轨迹, 返回 (final_correct, actions, env)。
    nonce 写入 prompt 后缀: 后端对相同 prompt 确定性输出, 必须扰动才能采样。"""
    env = KGEnv(question, ents, cats, adj, seed=0)
    actions = []
    while not env.done:
        obs = env.observation()
        if nonce:
            obs = obs + f"\n[sampling run {nonce}]"
        out = cached_chat(_msg(obs, _sys_prompts()[0]), temperature)
        acts = parse_json_blocks(out)
        a = acts[0] if acts else {}
        rec = env.act(a.get("relation", ""), a.get("neighbor", ""))
        actions.append(rec)
    return env.answer_correct, actions, env


# ---------------------------------------------------------------------------
# 方法 1: greedy
# ---------------------------------------------------------------------------
def method_greedy(question, ents, cats, adj, schema, cfg):
    correct, actions, env = run_trajectory(question, ents, cats, adj, schema,
                                           temperature=0.0)
    return {"correct": correct, "actions": actions,
            "final": env.ents[env.cur], "n_llm_calls": question["hop"]}


# ---------------------------------------------------------------------------
# 方法 2/3: 采样类 (SC / token-overlap BoN)
# ---------------------------------------------------------------------------
def method_sampling(question, ents, cats, adj, schema, cfg, mode):
    n = cfg.get("n_sample", 8)
    results = []
    with ThreadPoolExecutor(max_workers=min(n, 4)) as ex:
        futs = [ex.submit(run_trajectory, question, ents, cats, adj, schema,
                          1.0, nonce=f"s{i}") for i in range(n)]
        results = [f.result() for f in futs]

    finals = [env.ents[env.cur] for (_, _, env) in results]
    all_actions = [a for (_, a, _) in results]
    n_calls = sum(len(a) for a in all_actions)
    ents_rev = {v: kk for kk, v in ents.items()}

    if mode == "sc":
        votes = defaultdict(int)
        for f in finals:
            votes[f] += 1
        best = max(votes, key=votes.get)
        correct = best == question["answer"]
        best_i = 0
    elif mode == "tokbon":
        # 词面覆盖奖励(oracle 参照, 对齐 Kansal&Jha 的 token overlap)
        gt_tokens = {e.lower() for (e, _, _) in question["gt_path"]} | {
            question["answer"].lower()}
        best_i, best_cov = 0, -1.0
        for i, (_, actions, _) in enumerate(results):
            traj_tokens = {a["neighbor"].lower() for a in actions
                           if a.get("neighbor")}
            cov = (len(traj_tokens & gt_tokens) / max(1, len(gt_tokens))
                   if gt_tokens else 0.0)
            bonus = 0.5 if results[i][2].answer_correct else 0.0
            if cov + bonus > best_cov:
                best_cov, best_i = cov + bonus, i
        correct = results[best_i][0]
    else:  # bon_verifier: 可部署符号分重排(不用黄金答案/词面)
        def cur_after(actions_prefix):
            ents_rev2 = {v: k for k, v in ents.items()}
            cur = question["start_id"]
            for a in actions_prefix:
                nid = ents_rev2.get(a.get("neighbor", ""), -1)
                if any(r == a["relation"] and t == nid for (r, t) in adj[cur]):
                    cur = nid
            return cur

        def traj_score(i):
            (_, actions, env) = results[i]
            s = 0.0
            for j, a in enumerate(actions):
                s += symbolic_score(question, schema, ents, cats, adj,
                                    cur_after(actions[:j]),
                                    a["relation"], a.get("neighbor", ""),
                                    ents_rev, j)
            type_ok = 1.0 if cats.get(env.cur) == question["answer_type"] else 0.0
            return s / max(1, len(actions)) + type_ok
        best_i = max(range(len(results)), key=traj_score)
        correct = results[best_i][0]
    return {"correct": correct, "actions": all_actions[best_i],
            "all_finals": finals, "best_i": best_i,
            "final": finals[best_i],
            "n_llm_calls": n_calls}


# ---------------------------------------------------------------------------
# 方法 4 (本文): 符号引导 beam search
# ---------------------------------------------------------------------------
def symbolic_score(question, schema: Schema, ents, cats, adj,
                   cur_node, relation, neighbor_name, ents_rev, step_i):
    """C1+C2+C3 全部可部署(不用黄金答案): C3 用'类型可达'而非答案可达。

    step_i: 当前是第几步(0-based), 执行本动作后剩余步数 = hop - step_i - 1。
    """
    nid = ents_rev.get(neighbor_name)
    known = nid is not None            # 兼容整型ID域与字符串名域
    # C1 schema 合法
    h_type, t_type = cats[cur_node], (cats.get(nid, "UNKNOWN"))
    c1 = schema.conforms(h_type, relation, t_type)
    # C2 关系在当前节点的出边中存在(局部可执行)
    rel_ok = known and any(r == relation for (r, _) in adj[cur_node])
    # C3 从候选邻居出发, 剩余步数内(含自身)能否触达期望答案类型(BFS, 不用答案)
    remaining = max(0, question["hop"] - step_i - 1)
    frontier = {nid} if known else set()
    c3 = known and cats.get(nid) == question["answer_type"]
    for _ in range(remaining):
        if not frontier or c3:
            break
        frontier = {t for n2 in frontier for (_, t) in adj[n2]}
        if any(cats.get(x) == question["answer_type"] for x in frontier):
            c3 = True
    # 严格合取变体 (审稿人 R2[3]/R3#3 消融): min(C1,C2,C3), 违反任一检查即 0
    import os as _os
    if _os.environ.get("HGPRM_SYM_MODE") == "min":
        return float(min(c1, rel_ok, c3))
    return 0.4 * c1 + 0.3 * rel_ok + 0.3 * c3


def method_beam(question, ents, cats, adj, schema, cfg):
    """LLM 提议 ∪ 必需关系邻居 → C2 硬掩码 → C3+LLM 融合打分 → top-b。

    候选池构造是关键: 问题声明了每步必须走的关系 r_i (meta-path 约束),
    符号层据此做动作掩码(C2'), LLM 只需在同关系邻居中排序 → 职责正确分工。
    """
    import copy
    k = cfg.get("k_propose", 4)
    b = cfg.get("beam_width", 2)
    alpha = cfg.get("alpha", 0.6)
    ents_rev = {v: kk for kk, v in ents.items()}

    env0 = KGEnv(question, ents, cats, adj, seed=0)
    beams = [(0.0, env0, [])]
    n_calls = 0
    while beams and not all(e.done for (_, e, _) in beams):
        new_beams = []
        for (score, env, actions) in beams:
            if env.done:
                new_beams.append((score, env, actions))
                continue
            required_rel = (None if question.get("protocol") in ("open", "openqa")
                            else question["rel_seq"][env.step_i])
            # 候选池: (开放协议) 全部邻居 ∪ LLM 提议; (受控) 必需关系邻居 ∪ 提议
            # 池上限: HGPRM_POOL 环境变量 (默认 8; 金边丢弃鲁棒性实验用全池)
            import os as _osp
            _pool_cap = int(_osp.environ.get("HGPRM_POOL", "8"))
            if required_rel is None:
                same_rel = [(r, ents[t]) for (r, t) in
                            env.visible_neighbors()][:_pool_cap]
            else:
                same_rel = [(required_rel, ents[t])
                            for (r, t) in env.visible_neighbors()
                            if r == required_rel][:_pool_cap]
            out = cached_chat(_msg(env.observation(), _sys_prompts()[1]), 0.0)
            n_calls += 1
            llm_cands = parse_json_blocks(out)[:k]
            llm_scores = {}
            for c in llm_cands:
                key = (c.get("relation", ""), c.get("neighbor", ""))
                if key[0] and key[1]:
                    try:
                        llm_scores[key] = min(max(float(c.get("score", 0.5)), 0.0), 1.0)
                    except (TypeError, ValueError):
                        llm_scores[key] = 0.5
            pool = same_rel + [kk for kk in llm_scores if kk not in set(same_rel)]
            # --- C2' 硬掩码: 受控协议=必须遵守声明关系序列; 开放协议=C1 由符号分软引导 ---
            if required_rel is None or cfg.get("nomask"):
                masked = pool if pool else [("", env.ents[env.cur])]
            else:
                masked = [(rel, nb) for (rel, nb) in pool if rel == required_rel]
                if not masked:
                    masked = [(required_rel, env.ents[env.cur])]
            for (rel, nb) in masked:
                sym = symbolic_score(question, schema, ents, cats, adj,
                                     env.cur, rel, nb, ents_rev, env.step_i)
                llm_s = llm_scores.get((rel, nb), 0.5)
                fused = alpha * sym + (1 - alpha) * llm_s
                env2 = env.clone()   # 轻量克隆, 等价 deepcopy 但共享只读图
                env2.act(rel, nb)
                new_beams.append((score + fused, env2, actions + [{
                    "relation": rel, "neighbor": nb, "sym": sym,
                    "llm": llm_s, "fused": fused}]))
        new_beams.sort(key=lambda x: -x[0])
        beams = new_beams[:b]
        new_beams.sort(key=lambda x: -x[0])
        beams = new_beams[:b]
    # 终局选择: 先按"终点类型=问题声明类型"(可部署), 再按累计融合分
    def _rank(item):
        score, env, _ = item
        return (1 if cats.get(env.cur) == question["answer_type"] else 0, score)
    best_score, best_env, best_actions = max(beams, key=_rank)
    return {"correct": best_env.answer_correct, "actions": best_actions,
            "final": ents[best_env.cur], "score": best_score,
            "n_llm_calls": n_calls}


# ---------------------------------------------------------------------------
# HGNN 打分器(P2 训练后加载)
# ---------------------------------------------------------------------------
_hgnn = {"model": None, "meta": None, "adj_bin": None}


def hgnn_score(question, cur, relation, neighbor_name, ents, cats, adj,
               ents_rev, step_i):
    """加载训练好的 mini-HGT, 输出候选可部署稠密分(0-1)。"""
    if _hgnn["model"] is None:
        import torch
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_hgnn as TH
        from train_hgnn import MiniHGTScorer, DEVICE
        meta = json.loads((ROOT / "outputs" / "hgnn_meta.json").read_text())
        # 回填类型查找表(训练时全局, 推理进程需重建)
        TH._typ_of.update({int(k): v for k, v in meta["typ_of"].items()})
        sd = torch.load(ROOT / "outputs" / "hgnn_scorer.pt",
                        map_location=DEVICE, weights_only=True)
        rel_list = sorted(meta["rel_idx"], key=lambda k: meta["rel_idx"][k])
        model = MiniHGTScorer(len(ents), len(meta["typ_idx"]), len(rel_list))
        model.load_state_dict(sd); model.eval()
        # 类型直方图矩阵
        tidx = meta["typ_idx"]
        ab = __import__("torch").zeros(len(ents), len(tidx))
        for h in adj:
            for (_, t) in adj[h]:
                ab[h][tidx[cats[t]]] += 1
        _hgnn.update(model=model, meta=meta, adj_bin=ab)
    import torch
    m, meta = _hgnn["model"], _hgnn["meta"]
    nid = ents_rev.get(neighbor_name, 0)
    with torch.no_grad():
        s = m(
            torch.tensor([cur]),
            torch.tensor([nid]),
            torch.tensor([meta["rel_idx"].get(relation, 0)]),
            torch.tensor([meta["typ_idx"][question["answer_type"]]]),
            torch.tensor([float(question["hop"] - step_i - 1)]),
            _hgnn["adj_bin"])
    return float(torch.sigmoid(s)[0])


def method_beam_variant(question, ents, cats, adj, schema, cfg, mode):
    """beam 变体: mode='symonly'(纯符号) / 'fused'(符号+HGNN+LLM)。"""
    res = None
    if mode == "symonly":
        cfg2 = dict(cfg); cfg2["alpha"] = 1.0
        res = method_beam(question, ents, cats, adj, schema, cfg2)
    elif mode == "fused":
        # 复用 method_beam 主流程但注入 HGNN 分: 为简洁重写循环
        import copy
        b = cfg.get("beam_width", 2)
        k = cfg.get("k_propose", 4)
        ents_rev = {v: kk for kk, v in ents.items()}
        env0 = KGEnv(question, ents, cats, adj, seed=0)
        beams = [(0.0, env0, [])]
        n_calls = 0
        while beams and not all(e.done for (_, e, _) in beams):
            new_beams = []
            for (score, env, actions) in beams:
                if env.done:
                    new_beams.append((score, env, actions)); continue
                required_rel = question["rel_seq"][env.step_i]
                same_rel = [(required_rel, ents[t])
                            for (r, t) in env.visible_neighbors()
                            if r == required_rel][:8]
                out = cached_chat(_msg(env.observation(), _sys_prompts()[1]), 0.0)
                n_calls += 1
                llm_scores = {}
                for c in parse_json_blocks(out)[:k]:
                    key = (c.get("relation", ""), c.get("neighbor", ""))
                    if key[0] and key[1]:
                        try:
                            llm_scores[key] = min(max(float(c.get("score", .5)), 0.), 1.)
                        except (TypeError, ValueError):
                            llm_scores[key] = 0.5
                pool = same_rel + [kk for kk in llm_scores if kk not in set(same_rel)]
                masked = [(rel, nb) for (rel, nb) in pool if rel == required_rel]
                if not masked:
                    masked = [(required_rel, env.ents[env.cur])]
                for (rel, nb) in masked:
                    sym = symbolic_score(question, schema, ents, cats, adj,
                                         env.cur, rel, nb, ents_rev, env.step_i)
                    hn = hgnn_score(question, env.cur, rel, nb, ents, cats,
                                    adj, ents_rev, env.step_i)
                    llm_s = llm_scores.get((rel, nb), 0.5)
                    fused = 0.3 * sym + 0.4 * hn + 0.3 * llm_s
                    env2 = env.clone()  # 轻量克隆
                    env2.act(rel, nb)
                    new_beams.append((score + fused, env2, actions + [{
                        "relation": rel, "neighbor": nb, "sym": sym,
                        "hgnn": hn, "llm": llm_s, "fused": fused}]))
            new_beams.sort(key=lambda x: -x[0])
            beams = new_beams[:b]

        def _rank(item):
            score, env, _ = item
            return (1 if cats.get(env.cur) == question["answer_type"] else 0, score)
        best_score, best_env, best_actions = max(beams, key=_rank)
        res = {"correct": best_env.answer_correct, "actions": best_actions,
               "final": ents[best_env.cur], "score": best_score,
               "n_llm_calls": n_calls}
    return res


# ---------------------------------------------------------------------------
# 分发
# ---------------------------------------------------------------------------
def run_method(method, question, ents, cats, adj, schema, cfg=None):
    cfg = cfg or {}
    if method == "greedy":
        return method_greedy(question, ents, cats, adj, schema, cfg)
    if method == "sc":
        return method_sampling(question, ents, cats, adj, schema, cfg, "sc")
    if method == "tokbon":
        return method_sampling(question, ents, cats, adj, schema, cfg, "tokbon")
    if method == "bon_verifier":
        return method_sampling(question, ents, cats, adj, schema, cfg,
                               "bon_verifier")
    if method == "beam":
        return method_beam(question, ents, cats, adj, schema, cfg)
    if method == "beam_symonly":
        return method_beam_variant(question, ents, cats, adj, schema, cfg,
                                   "symonly")
    if method == "beam_fused":
        return method_beam_variant(question, ents, cats, adj, schema, cfg,
                                   "fused")
    if method == "beam_nomask":
        cfg2 = dict(cfg); cfg2["nomask"] = True
        return method_beam(question, ents, cats, adj, schema, cfg2)
    if method == "beam_b1":
        cfg2 = dict(cfg); cfg2["beam_width"] = 1
        return method_beam(question, ents, cats, adj, schema, cfg2)
    if method == "beam_a04":
        cfg2 = dict(cfg); cfg2["alpha"] = 0.4
        return method_beam(question, ents, cats, adj, schema, cfg2)
    if method == "beam_a08":
        cfg2 = dict(cfg); cfg2["alpha"] = 0.8
        return method_beam(question, ents, cats, adj, schema, cfg2)
    if method == "tog":
        return method_tog(question, ents, cats, adj, schema, cfg)
    if method == "schema_prompt":
        return method_schema_prompt(question, ents, cats, adj, schema, cfg)
    if method == "cot_retry":
        return method_cot_retry(question, ents, cats, adj, schema, cfg)
    raise ValueError(method)


# ---------------------------------------------------------------------------
# ToG 基线: 多轮交互式遍历(Think-on-Graph 风格)
# 每步: LLM 看当前邻居 → 选边 → LLM 自评"是否已到达答案" → 停或续
# 不用符号层, 不用 beam, 纯 LLM 自主决策
# ---------------------------------------------------------------------------
def method_tog(question, ents, cats, adj, schema, cfg):
    from env.kg_env import KGEnv
    env = KGEnv(question, ents, cats, adj, seed=0)
    actions = []
    n_calls = 0
    SYSTEM_TOG = (
        "You are a knowledge graph reasoner. Given the current entity "
        "and its available edges, do two things:\n"
        "1. Think step-by-step about which edge to follow next.\n"
        "2. Decide if you can now answer the question.\n"
        "Reply ONLY as JSON: {\"think\": \"<brief reasoning>\", "
        "\"next_relation\": \"<relation or null if done>\", "
        "\"next_neighbor\": \"<entity name or null>\", "
        "\"answer\": \"<entity name if done, else null>\"}"
    )
    while not env.done:
        obs = env.observation()
        out = cached_chat(
            [{"role": "system", "content": SYSTEM_TOG},
             {"role": "user", "content": obs}], 0.0, max_tokens=256)
        n_calls += 1
        acts = parse_json_blocks(out)
        a = acts[0] if acts else {}
        # 如果 LLM 声称已到达答案, 结束
        ans = a.get("answer")
        if ans and ans != "null":
            nid = env.ename2id.get(ans, -1)
            if nid >= 0:
                # 走到答案节点
                for (r, t) in adj[env.cur]:
                    if ents[t] == ans:
                        env.act(r, ans)
                        actions.append({"relation": r, "neighbor": ans,
                                        "think": a.get("think", "")})
                        break
                # 填充剩余步数(stay)
                while not env.done:
                    actions.append({"relation": "", "neighbor": ""})
                    env.step_i += 1
                    if env.step_i >= env.hop:
                        env.done = True
                break
        rel = a.get("next_relation", "")
        nb = a.get("next_neighbor", "")
        if not rel or not nb or rel == "null" or nb == "null":
            rel, nb = "", ""
        rec = env.act(rel, nb)
        actions.append({"relation": rel, "neighbor": nb,
                        "think": a.get("think", "")})
    return {"correct": env.answer_correct, "actions": actions,
            "final": ents[env.cur], "n_llm_calls": n_calls}


# ---------------------------------------------------------------------------
# CoT-retry 基线: 一次性思维链输出完整路径, 错了重试(最多 R 次)
# ---------------------------------------------------------------------------
def method_cot_retry(question, ents, cats, adj, schema, cfg):
    from env.kg_env import KGEnv
    max_retries = cfg.get("cot_retries", 3)
    SYSTEM_COT = (
        "You are a graph reasoner. Plan the ENTIRE path at once.\n"
        "Given the question and starting entity, output a JSON array "
        "of steps: [{\"relation\": \"...\", \"neighbor\": \"...\"}, ...]. "
        "Each step follows one edge. Think carefully about types."
    )
    best_correct = False
    best_actions = []
    n_calls = 0
    q = question

    for attempt in range(max_retries + 1):
        env = KGEnv(q, ents, cats, adj, seed=0)
        prompt = (
            f"Question: Start at '{q['start']}'. Follow these relations "
            f"in order: {' -> '.join(q['rel_seq'])}. The final entity "
            f"should be of type '{q['answer_type']}'.\n"
            f"Starting entity: {q['start']} [{cats[q['start_id']]}]\n"
            f"Output the full {q['hop']}-step path as JSON array."
        )
        if attempt > 0:
            prompt += f"\n(Attempt {attempt+1}. Previous path was wrong.)"
        out = cached_chat(
            [{"role": "system", "content": SYSTEM_COT},
             {"role": "user", "content": prompt}], 0.0, max_tokens=512)
        n_calls += 1
        # 解析 JSON 数组
        steps = []
        import re as _re
        for m in _re.finditer(r'\{[^{}]*\}', out):
            try:
                steps.append(json.loads(m.group(0)))
            except json.JSONDecodeError:
                pass
        actions = []
        for step in steps[:q["hop"]]:
            rel = step.get("relation", "")
            nb = step.get("neighbor", "")
            rec = env.act(rel, nb)
            actions.append({"relation": rel, "neighbor": nb})
        # 补齐
        while not env.done:
            actions.append({"relation": "", "neighbor": ""})
            env.act("", "")
        if env.answer_correct:
            return {"correct": True, "actions": actions,
                    "final": ents[env.cur], "n_llm_calls": n_calls}
        if not best_actions:
            best_actions = actions
    return {"correct": False, "actions": best_actions,
            "final": "", "n_llm_calls": n_calls}


# ---------------------------------------------------------------------------
# Schema-in-Prompt 基线: 把 C1/C2 的约束信息写进 prompt 文字, 让 LLM 自行过滤
# 与 C2' 硬掩码拿到完全相同的信息, 但通过 prompt 而非确定性掩码
# 目的: 分离"约束信息" vs "约束机制"的贡献
# ---------------------------------------------------------------------------
def method_schema_prompt(question, ents, cats, adj, schema, cfg):
    from env.kg_env import KGEnv
    env = KGEnv(question, ents, cats, adj, seed=0)
    actions = []
    q = question

    SYSTEM_SCHEMA = (
        "You are a precise graph reasoner executing a relation sequence. "
        "You MUST follow the schema constraints below. "
        "Reply with ONLY one JSON object: "
        '{"relation": "<relation>", "neighbor": "<entity name>"} '
        "Copy names EXACTLY as given."
    )

    while not env.done:
        # 构造带 schema 约束的观测
        obs = env.observation()
        req_rel = q["rel_seq"][env.step_i] if env.step_i < len(q["rel_seq"]) else ""
        ans_type = q["answer_type"]
        # 获取当前实体的类型
        cur_type = cats.get(env.cur, "UNKNOWN")
        # Schema 约束文字(与 C1/C2 相同的信息)
        schema_text = (
            f"\n\n--- SCHEMA CONSTRAINTS (MUST FOLLOW) ---\n"
            f"1. The next relation MUST be '{req_rel}'. "
            f"Do NOT choose any other relation.\n"
            f"2. The tail entity type should be compatible with the schema "
            f"for ({cur_type}, {req_rel}, ?).\n"
            f"3. The final entity should be of type '{ans_type}'.\n"
            f"Reject any candidate edge that violates these constraints.\n"
            f"--- END CONSTRAINTS ---"
        )
        full_obs = obs + schema_text

        out = cached_chat(
            [{"role": "system", "content": SYSTEM_SCHEMA},
             {"role": "user", "content": full_obs}], 0.0)
        acts = parse_json_blocks(out)
        a = acts[0] if acts else {}
        rec = env.act(a.get("relation", ""), a.get("neighbor", ""))
        actions.append({"relation": a.get("relation", ""),
                        "neighbor": a.get("neighbor", "")})

    return {"correct": env.answer_correct, "actions": actions,
            "final": ents[env.cur], "n_llm_calls": question["hop"]}
