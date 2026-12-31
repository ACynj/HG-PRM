#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/build_webqsp_sft.py — 公平微调对比 (R1-7/R3-6 的后续实验)
RoG-7B 的 85% 来自在 WebQSP 训练集 (带答案实体) 上微调; 为了做"微调 vs 微调"的比较, 这里用同一训练集
构造步进式 SFT 数据: 每题在 RoG 给的子图内沿 "起始实体 → 答案实体" 的有向最短路 (2–3 跳) 逐步生成与
测试时完全相同的观测 (KGEnv.observation, openqa 协议; 黄金边保证可见、位置由确定性种子放置),
动作 = 该步的 {"relation", "neighbor"} JSON. 图 = 全部训练题子图合并 (与测试集同样的合并方式).
输出 outputs/sft_webqsp.json (SFT rows) + data/questions_webqsp_train.json (转换后的训练题, 含 gt_path)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from env.kg_env import KGEnv  # noqa: E402
from build_dataset_webqsp import domain_of  # noqa: E402

SRC = ROOT / "data" / "webqsp_src" / "data"
import sys
ALL_HOPS = "--all-hops" in sys.argv   # 含 1 跳可达的题 (每题 hop = 路径长度), 用满 RoG 的全部训练题
SUFFIX = "_all" if ALL_HOPS else ""
OUT_ROWS = ROOT / "outputs" / f"sft_webqsp{SUFFIX}.json"
OUT_Q = ROOT / "data" / f"questions_webqsp_train{SUFFIX}.json"
HOPS = 4  # 测试题相同的步预算 (questions_webqsp.json: hop=4); --all-hops 时每题 hop = 路径长度


def load_split(pattern):
    rows = []
    for f in sorted(SRC.glob(pattern)):
        rows += pq.read_table(f).to_pylist()
    return rows


def shortest_path(adj, src, targets, maxd=3):
    """有向 BFS; 返回 (path_nodes, path_rels) 或 None."""
    parent = {src: None}
    dq = deque([(src, 0)])
    while dq:
        n, d = dq.popleft()
        if n in targets and n != src:
            nodes, rels = [n], []
            while parent[n] is not None:
                p, r = parent[n]
                rels.append(r); nodes.append(p)
                n = p
            return nodes[::-1], rels[::-1]
        if d >= maxd:
            continue
        for r, t in adj[n]:
            if t not in parent:
                parent[t] = (n, r)
                dq.append((t, d + 1))
    return None


def main():
    rows = load_split("train-*.parquet")
    print(f"train rows: {len(rows)}")
    kept, skipped = [], defaultdict(int)
    for it in rows:
        q_ent = (it.get("q_entity") or [None])[0]
        answers = sorted(set(it.get("a_entity") or []))
        g = it.get("graph") or []
        if not q_ent or not answers:
            skipped["no start/answer"] += 1; continue
        if not g:   # 训练不限子图大小 (测试集的 ≤3000 边过滤只是为了评测可分层)
            skipped["empty graph"] += 1; continue
        adj_q = defaultdict(list)
        for h, r, t in g:
            adj_q[h].append((r, t))
        sp = shortest_path(adj_q, q_ent, set(answers))
        _lo = 1 if ALL_HOPS else 2
        if not sp or not (_lo <= len(sp[1]) <= 3):
            skipped[f"no directed {_lo}-3 hop path to an answer"] += 1; continue
        nodes, rels = sp
        kept.append({"qid": it["id"], "question": it["question"], "start": q_ent,
                     "answers": answers, "graph": g,
                     "gt_path": [[nodes[i], rels[i], nodes[i + 1]] for i in range(len(rels))]})
    print(f"kept {len(kept)} | skipped {dict(skipped)}")
    lens = defaultdict(int)
    for k in kept:
        lens[len(k["gt_path"])] += 1
    print(f"path length distribution: {dict(lens)}")

    # 合并图 (与 build_dataset_webqsp 相同: 名字即实体; 类型 = 出边关系 domain 前缀, 否则 fb.leaf)
    adj_all = defaultdict(list)
    for k in kept:
        for h, r, t in k["graph"]:
            adj_all[h].append((r, t)); adj_all[t]
    for n in list(adj_all):
        adj_all[n] = list(dict.fromkeys(adj_all[n]))
    ents = {n: n for n in adj_all}
    cats = {n: (domain_of(e[0][0]) if e else "fb.leaf") for n, e in adj_all.items()}
    print(f"merged graph: {len(ents)} nodes, {sum(len(v) for v in adj_all.values())} edges")

    questions, sft_rows = [], []
    for k in kept:
        q = {"qid": k["qid"], "hop": (len(k["gt_path"]) if ALL_HOPS else HOPS), "protocol": "openqa", "question": k["question"],
             "start": k["start"], "start_id": k["start"], "answers": k["answers"],
             "answer_ids": k["answers"], "n_finals": len(k["answers"]),
             "answer_type": cats.get(k["answers"][0], "fb.leaf"), "min_dist": len(k["gt_path"]),
             "graph_size": len(k["graph"]), "distract_avg": len(adj_all[k["start"]]),
             "distract_max": len(adj_all[k["start"]]),
             "gt_path": [tuple(x) for x in k["gt_path"]], "rel_seq": [], "type_seq": [],
             "split_comp": "seen"}
        env = KGEnv(q, ents, cats, adj_all)
        n_before = len(sft_rows)
        for i, (h, r, t) in enumerate(q["gt_path"]):
            neigh = env.visible_neighbors()
            if (r, t) not in neigh:
                break  # 黄金边不可见 (不应发生: gt_path 协议保证可见)
            sft_rows.append({"prompt": env.observation(),
                             "response": json.dumps({"relation": r, "neighbor": t})})
            if not env.act(r, t)["valid"]:
                break
        if len(sft_rows) == n_before:
            continue
        questions.append(q)
    OUT_Q.write_text(json.dumps({"source": "WebQSP (RoG-processed, train split) with one shortest "
                                            "directed start->answer path per question",
                                  "questions": questions}, ensure_ascii=False, indent=1))
    OUT_ROWS.write_text(json.dumps(sft_rows, ensure_ascii=False))
    print(f"SFT rows: {len(sft_rows)} from {len(questions)} questions; "
          f"avg prompt {sum(len(r['prompt']) for r in sft_rows) / len(sft_rows):.0f} chars")
    print(f"-> {OUT_ROWS}\n-> {OUT_Q}")


if __name__ == "__main__":
    main()
