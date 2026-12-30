#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/build_dataset_big.py — 审稿 R1-5: 扩大 DPO 训练集所需的额外 UMLS 训练题

与 build_dataset.py 完全相同的构造过程 (随机起点 + 可走通的关系序列 + 唯一可达终点 +
答案≠起点), 但:
  * 只采样 **seen** 类型序列 (原 160 题中 split_comp=seen 的 (relation, tail_type) 序列),
    held-out 组合一题都不含 → 评测集的组合泛化定义不变;
  * 排除与原 160 题完全相同的 (start, rel_seq, answer);
  * 每个类型序列最多 MAX_PER_SEQ 题, 每个 hop 桶目标 PER_HOP 题.
输出 data/questions_train_big.json (含原 schema 字段, 供 KGEnv / run_method 使用).
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_dataset import load, build_adj  # noqa: E402


def ends_set(adj, start, rel_seq):
    """只算可达终点集合 (不存路径), 避免 5 跳时路径数指数膨胀."""
    nodes = {start}
    for r in rel_seq:
        nxt = {t for n in nodes for (rr, t) in adj[n] if rr == r}
        if not nxt:
            return set()
        nodes = nxt
    return nodes


def first_path(adj, start, rel_seq):
    """唯一终点已知时, 按层回溯一条黄金路径 (每层只在前向可达集里选前驱)."""
    levels = [{start}]
    for r in rel_seq:
        levels.append({t for n in levels[-1] for (rr, t) in adj[n] if rr == r})
    cur = next(iter(levels[-1]))
    path = []
    for i in range(len(rel_seq) - 1, -1, -1):
        r = rel_seq[i]
        preds = [h for h in levels[i] if any(rr == r and t == cur for (rr, t) in adj[h])]
        h = min(preds)                   # 确定性: 取最小 id
        path.append((h, r, cur))
        cur = h
    return next(iter(levels[-1])), list(reversed(path))


OUT = ROOT / "data" / "questions_train_big.json"
SEED = 2026
PER_HOP = 400
HOPS = [2, 3, 4, 5]
MAX_PER_SEQ = 40


def main():
    rng = random.Random(SEED)
    orig = json.loads((ROOT / "data" / "questions.json").read_text())
    seen_keys = {tuple(tuple(x) for x in q["type_seq"]) for q in orig["questions"] if q["split_comp"] == "seen"}
    heldout_keys = {tuple(tuple(x) for x in q["type_seq"]) for q in orig["questions"] if q["split_comp"] == "heldout"}
    orig_ids = {(q["start"], tuple(q["rel_seq"]), q["answer"]) for q in orig["questions"]}
    orig_starts = {q["start"] for q in orig["questions"]}
    ents, rels, cats, triples = load()
    adj = build_adj(triples)

    questions = []
    seq_count = defaultdict(int)
    for hop in HOPS:
        attempts = 0
        got = 0
        while got < PER_HOP and attempts < 400000:
            attempts += 1
            start = rng.choice(list(ents))
            nodes = {start}
            rel_seq = []
            ok = True
            for _ in range(hop):
                pool = sorted({r for n in nodes for (r, _) in adj[n]})
                if not pool:
                    ok = False
                    break
                r = rng.choice(pool)
                nxt = {t for n in nodes for (rr, t) in adj[n] if rr == r}
                if not nxt:
                    ok = False
                    break
                rel_seq.append(r)
                nodes = nxt
            if not ok:
                continue
            ends = ends_set(adj, start, rel_seq)
            if len(ends) != 1:
                continue
            ans = next(iter(ends))
            if ans == start:
                continue
            ans, gt = first_path(adj, start, rel_seq)
            if len(gt) != hop:
                continue
            tkey = tuple((r, cats[t]) for (_, r, t) in gt)
            if tkey not in seen_keys or tkey in heldout_keys:
                continue                      # 只用 seen 组合
            if (ents[start], tuple(rel_seq), ents[ans]) in orig_ids:
                continue                      # 不复制评测题
            if ents[start] in orig_starts:
                continue                      # 起点实体也不与评测题重合 (更严格的无泄漏)
            if seq_count[tkey] >= MAX_PER_SEQ:
                continue
            distract = [sum(1 for (rr, _) in adj[h] if rr == r) for (h, r, t) in gt]
            seq_count[tkey] += 1
            questions.append({
                "qid": f"big-h{hop}-{got:04d}",
                "hop": hop,
                "start": ents[start], "start_id": start,
                "rel_seq": rel_seq,
                "answer": ents[ans], "answer_id": ans, "answer_type": cats[ans],
                "gt_path": [(ents[h], r, ents[t]) for (h, r, t) in gt],
                "type_seq": list(tkey),
                "distract_avg": sum(distract) / len(distract),
                "distract_max": max(distract),
                "split_comp": "seen",
            })
            got += 1
    OUT.write_text(json.dumps({
        "source": orig["source"], "schema": orig["schema"],
        "n_entities": orig["n_entities"], "n_relations": orig["n_relations"],
        "n_triples": orig["n_triples"], "questions": questions,
    }, ensure_ascii=False, indent=1))
    for hop in HOPS:
        qs = [q for q in questions if q["hop"] == hop]
        print(f"hop={hop}: {len(qs)} questions, avg-distract "
              f"{sum(q['distract_avg'] for q in qs) / max(1, len(qs)):.1f}")
    print(f"unique seen type-seqs used: {len(seq_count)} / {len(seen_keys)}; "
          f"total {len(questions)} -> {OUT}")


if __name__ == "__main__":
    main()
