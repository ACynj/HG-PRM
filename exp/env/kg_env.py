#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
env/kg_env.py — UMLS 多跳遍历推理环境

任务形式(受控遍历, 对齐 GraphPRM/NLGraph 设定):
  问题 = (起始实体, 有序关系序列, 期望答案类型)
  动作 = 从当前实体选择一条出边 (relation, neighbor)
  执行 hop 步后所在实体即答案; 落在 GT 实体 = 正确

环境特性:
  - 观测只暴露当前实体的邻居(含类型), 不给全图 → 每步是真实决策
  - 邻居上限 40, 恒包含黄金邻居(信息可得, 选择是难点)
  - 无效动作(不存在的边)记违规并停留原地(消耗步数), 对齐 KG-R1 处理
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stable_hash(s) -> int:
    """跨进程稳定的确定性哈希(替代 Python 进程加盐的 hash())。"""
    import hashlib
    return int(hashlib.md5(str(s).encode()).hexdigest()[:8], 16)

MAX_NEIGHBORS = 40


def load_all():
    src = ROOT / "data" / "umls_src"
    ents, rels, cats = {}, {}, {}
    for line in (src / "entities.txt").read_text().splitlines():
        i, n = line.split("\t"); ents[int(i)] = n
    for line in (src / "relations.txt").read_text().splitlines():
        i, n = line.split("\t"); rels[int(i)] = n
    for line in (src / "entity_category.txt").read_text().splitlines():
        i, c = line.split("\t"); cats[int(i)] = c
    adj = defaultdict(list)
    for line in (src / "triples.txt").read_text().splitlines():
        r, h, t = line.split("\t")
        adj[int(h)].append((rels[int(r)], int(t)))
    return ents, cats, adj


class KGEnv:
    def __init__(self, question: dict, ents: dict, cats: dict, adj: dict,
                 seed: int = 0):
        self.q = question
        self.ents, self.cats, self.adj = ents, cats, adj
        if seed == 0:
            # 默认: 确定性种子 (可被 HGPRM_ORDER_SEED 参数化为多顺序协议)
            import os as _os
            _osn = _os.environ.get("HGPRM_ORDER_SEED", "0")
            _key = question["qid"] if _osn == "0" else (question["qid"], _osn)
            seed = stable_hash(_key) & 0xffff
        self.rng = random.Random(seed)
        self.cur = question["start_id"]
        self.step_i = 0
        self.hop = question["hop"]
        self.done = False
        self.visited = {question["start_id"]}

    # ---- 观测 --------------------------------------------------------
    def visible_neighbors(self):
        """当前实体的邻居列表(截断至 MAX_NEIGHBORS)。

        协议: 黄金边(gt_path 名字->ID 解析)保证恒在列表内, 位置由
        确定性种子随机放置; 其余邻居按 env 种子洗牌填充。
        """
        gt_next = None
        if self.q.get("gt_path") and self.step_i < len(self.q["gt_path"]):
            gt_next = self.q["gt_path"][self.step_i]
        _rev = getattr(self, "_rev", None)
        if _rev is None:
            _rev = self._rev = {v: k for k, v in self.ents.items()}
        gt_pair = None
        if gt_next:
            _tid = _rev.get(gt_next[2])
            if _tid is not None:
                gt_pair = (gt_next[1], _tid)
        pairs = list(dict.fromkeys(self.adj[self.cur]))  # 去重保序
        import os as _os
        _osn = _os.environ.get("HGPRM_ORDER_SEED", "0")
        _gold_ok = (gt_pair is not None
                    and any(p == gt_pair for p in pairs))
        others = [p for p in pairs if p != gt_pair] if _gold_ok else pairs
        self.rng.shuffle(others)
        keep = others[:MAX_NEIGHBORS]
        if _gold_ok and gt_pair not in keep:
            if keep:
                keep[-1] = gt_pair  # 金边被截则替换末位, 保证恒含
            else:
                keep = [gt_pair]
        if _gold_ok:
            import os as _os2
            if _os2.environ.get("HGPRM_GOLD_FIRST"):
                rest = [p for p in keep if p != gt_pair]
                keep = [gt_pair] + rest[:MAX_NEIGHBORS - 1]
            else:
                _key = (self.q["qid"], self.step_i) if _osn == "0" else (
                    self.q["qid"], self.step_i, _osn)
                rest = [p for p in keep if p != gt_pair]
                _pos = stable_hash(("pos",) + (_key,)) % (len(rest) + 1)
                keep = rest[:_pos] + [gt_pair] + rest[_pos:]
            # --- 金边丢弃鲁棒性协议 (R1#1/R2[5]/R3#5) ---
            # 以概率 p 将金边从候选列表移除 (确定性种子: 题号×步数×排序种子),
            # 空位由被截断的普通邻居回填 → 列表长度不泄漏金边是否在场。
            _dp = _os2.environ.get("HGPRM_GOLD_DROPOUT", "")
            if _dp:
                _p = float(_dp)
                if _p > 0.0:
                    _okey = (self.q["qid"], self.step_i) if _osn == "0" else (
                        self.q["qid"], self.step_i, _osn)
                    _u = stable_hash(("goldrop",) + (_okey,)) % 10**8 / 10**8
                    if _u < _p:
                        keep = [pp for pp in keep if pp != gt_pair]
                        for _bf in others:
                            if len(keep) >= MAX_NEIGHBORS:
                                break
                            if _bf not in keep:
                                keep.append(_bf)
        return keep

    def observation(self) -> str:
        import os as _os
        q = self.q
        # 提示词/上下文变体 (审稿 R4-5 扫描): HGPRM_PROMPT_VARIANT 可用 "+" 组合
        #   q2 / q3          问题头的改写 (linguistic variation)
        #   amb_notype       候选边不显示 [类型] 注释 (context ambiguity)
        #   amb_nohint       问题头不给出答案类型提示 (context ambiguity)
        flags = set(_os.environ.get("HGPRM_PROMPT_VARIANT", "").split("+"))
        show_types = "amb_notype" not in flags
        neigh = self.visible_neighbors()
        lines = [f"- ({r}) -> {self.ents[t]}" +
                 (f" [{self.cats[t]}]" if show_types else "")
                 for (r, t) in neigh]
        hint = "" if "amb_nohint" in flags else None
        if q.get("protocol") == "openqa":
            head = (f"Question: {q['question']}\nAnswer it by navigating "
                    f"the knowledge graph: starting from '{q['start']}', "
                    f"follow one edge per step (you have {q['hop']} steps) "
                    f"and finish on the entity that answers the question.\n")
        elif q.get("protocol") == "open":
            head = (f"Question: Starting from '{q['start']}' "
                    f"({self.cats[q['start_id']]}), reach any entity of type "
                    f"'{q['answer_type']}' in exactly {q['hop']} steps by "
                    f"following edges. Choose the best edge at each step.\n")
        elif "q2" in flags:
            head = (f"Question: Your starting node is '{q['start']}'. "
                    f"Walk the graph by taking these relations one after "
                    f"another: {', then '.join(q['rel_seq'])}. "
                    + (hint if hint is not None else
                       f"Stop on a node whose type is '{q['answer_type']}'.")
                    + "\n")
        elif "q3" in flags:
            head = (f"Question: Beginning at '{q['start']}', traverse the "
                    f"relation chain {' → '.join(q['rel_seq'])} in exactly "
                    f"the order given. "
                    + (hint if hint is not None else
                       f"The node you end on must have type '{q['answer_type']}'.")
                    + "\n")
        else:
            head = (f"Question: Start at entity '{q['start']}'. Follow these "
                    f"relations in order: {' -> '.join(q['rel_seq'])}. "
                    + (hint if hint is not None else
                       f"The final entity should be of type "
                       f"'{q['answer_type']}'.") + "\n")
        cur = f"{self.ents[self.cur]}" + (
            f" [{self.cats[self.cur]}]" if show_types else "")
        return (head +
                f"You are currently at: {cur} "
                f"(step {self.step_i + 1}/{q['hop']})\n"
                f"Available edges:\n" + "\n".join(lines))

    # ---- 动作 --------------------------------------------------------
    def clone(self):
        """beam 展开用的轻量克隆: 共享只读图结构, 只复制小状态。

        语义与 deepcopy(env) 等价 (ents/cats/adj/q 从不被本类修改),
        但避免对整图 (aminer 439k 节点) 逐候选深拷贝。
        """
        import random as _random
        e = KGEnv.__new__(KGEnv)
        e.q = self.q
        e.ents, e.cats, e.adj = self.ents, self.cats, self.adj
        e.cur, e.step_i = self.cur, self.step_i
        e.hop, e.done = self.hop, self.done
        e.visited = set(self.visited)
        e.rng = _random.Random()
        e.rng.setstate(self.rng.getstate())
        return e

    def act(self, relation: str, neighbor_name: str) -> dict:
        """执行一步。返回 {valid, moved, violation, prev, cur}。"""
        nid = self.ename2id.get(neighbor_name, -1)
        prev = self.cur
        pairs = {(r, t) for (r, t) in self.adj[self.cur]}
        if isinstance(nid, int) and nid < 0:
            valid = False            # 整型ID域: 查无此实体
        else:
            valid = (relation, nid) in pairs   # 字符串名域(如WebQSP)
        if valid:
            self.cur = nid
            self.visited.add(nid)
        self.step_i += 1
        if self.step_i >= self.hop:
            self.done = True
        return {"valid": valid, "violation": not valid, "prev": prev,
                "cur": self.cur, "relation": relation,
                "neighbor": neighbor_name}

    # ---- 名字 -> id ---------------------------------------------------
    @property
    def ename2id(self):
        if not hasattr(self, "_e2i"):
            self._e2i = {v: k for k, v in self.ents.items()}
        return self._e2i

    @property
    def answer_correct(self) -> bool:
        finals = self.q.get("answer_ids") or [self.q.get("answer_id")]
        if self.q.get("protocol") == "openqa":
            return bool(self.visited & set(finals))   # visit-based
        return self.cur in finals


# ---------------------------------------------------------------------------
# 事后诊断指标(用黄金信息, 仅用于评估不用于决策)
# ---------------------------------------------------------------------------
def diagnose_trajectory(question, adj, ents, cats, actions):
    """逐动作的 oracle 诊断: 类型合法? 在轨? (供 dead-end/type-validity 指标)
    开放协议下 dead-end 无 declared 程序可判, 仅计违规。"""
    n_viol = n_dead = 0
    cur = question["start_id"]
    open_mode = question.get("protocol") in ("open", "openqa")
    for i, a in enumerate(actions):
        valid_edge = False
        for (r, t) in adj[cur]:
            if r == a["relation"] and ents.get(t) == a["neighbor"]:
                valid_edge = True; cur = t; break
        if not valid_edge:
            n_viol += 1
            continue
        if open_mode:
            continue
        remaining = question["rel_seq"][i + 1:]
        frontier = {cur}
        for r in remaining:
            frontier = {t for n in frontier for (rr, t) in adj[n] if rr == r}
            if not frontier:
                break
        finals = set(question.get("answer_ids") or [question.get("answer_id")])
        if not (finals & frontier):
            n_dead += 1
    return {"type_violations": n_viol, "dead_ends": n_dead,
            "n_steps": len(actions)}
