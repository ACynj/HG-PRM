#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/build_dpo_pairs_big.py — 审稿 R1-5: 由扩大训练集的轨迹构建 DPO 偏好对
逻辑与 dpo_data.py 完全一致 (同状态配对; process 对按 on-track/边合法; outcome 对按所在轨迹对错),
只是数据源换成 results_train_big.jsonl (+ 原 results_main.jsonl 的 seen 题), SFT 行来自全部 seen 题黄金路径.
输出 outputs/dpo_data_big.json
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from env.kg_env import load_all  # noqa: E402
from dpo_data import rebuild_obs, ontrack  # noqa: E402

SEED = 5


def main():
    rng = random.Random(SEED)
    orig = json.loads((ROOT / "data" / "questions.json").read_text())
    big = json.loads((ROOT / "data" / "questions_train_big.json").read_text())
    qmap = {q["qid"]: q for q in orig["questions"]}
    qmap.update({q["qid"]: q for q in big["questions"]})
    ents, cats, adj = load_all()
    ents_rev = {v: k for k, v in ents.items()}

    recs = []
    for fn, tag in [("results_train_big.jsonl", "big"), ("results_main.jsonl", "orig")]:
        p = ROOT / "outputs" / fn
        if not p.exists():
            continue
        for l in p.read_text().splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if "error" in r or r.get("method") in ("bon_verifier",) or r["qid"] not in qmap:
                continue
            if tag == "orig" and r["method"] not in ("greedy", "sc", "tokbon", "beam"):
                continue
            r["_src"] = tag
            recs.append(r)

    groups = defaultdict(list)
    for r in recs:
        q = qmap[r["qid"]]
        finals = set(q.get("answer_ids", [q["answer_id"]]))
        cur = q["start_id"]
        for i, a in enumerate(r["actions"]):
            rel, nb = a["relation"], a.get("neighbor", "")
            nid = ents_rev.get(nb, -1)
            edge_ok = any(rr == rel and t == nid for (rr, t) in adj[cur])
            otk = edge_ok and ontrack(adj, nid, q["rel_seq"][i + 1:], finals)
            groups[(r["qid"], cur, i)].append(
                ({"relation": rel, "neighbor": nb}, otk, edge_ok, r["correct"]))
            if edge_ok:
                cur = nid

    def act_str(a):
        return json.dumps({"relation": a["relation"], "neighbor": a["neighbor"]})

    pairs_process, pairs_outcome = [], []
    n_states = 0
    for (qid, node, step_i), acts in groups.items():
        q = qmap[qid]
        if q["split_comp"] != "seen":
            continue
        n_states += 1
        prompt = rebuild_obs(q, ents, cats, adj, node, step_i, ents_rev)
        uniq = {}
        for a, otk, eok, corr in acts:
            key = act_str(a)
            if key not in uniq or (otk, eok) > (uniq[key][1], uniq[key][2]):
                uniq[key] = (a, otk, eok, corr)
        cand = list(uniq.values())
        if len(cand) < 2:
            continue
        cand_p = sorted(cand, key=lambda x: (x[1], x[2]), reverse=True)
        if cand_p[0][1] != cand_p[-1][1] or cand_p[0][2] != cand_p[-1][2]:
            pairs_process.append({"prompt": prompt, "chosen": act_str(cand_p[0][0]),
                                  "rejected": act_str(cand_p[-1][0])})
        cand_o = sorted(cand, key=lambda x: x[3], reverse=True)
        if cand_o[0][3] and not cand_o[-1][3]:
            pairs_outcome.append({"prompt": prompt, "chosen": act_str(cand_o[0][0]),
                                  "rejected": act_str(cand_o[-1][0])})

    sft_rows = []
    for q in list(orig["questions"]) + list(big["questions"]):
        if q["split_comp"] != "seen":
            continue
        cur = q["start_id"]
        for i, (hn, r, tn) in enumerate(q["gt_path"]):
            prompt = rebuild_obs(q, ents, cats, adj, cur, i, ents_rev)
            sft_rows.append({"prompt": prompt, "response": json.dumps({"relation": r, "neighbor": tn})})
            cur = ents_rev[tn]

    rng.shuffle(pairs_process)
    rng.shuffle(pairs_outcome)
    out = ROOT / "outputs" / "dpo_data_big.json"
    out.write_text(json.dumps({"pairs_process": pairs_process, "pairs_outcome": pairs_outcome,
                               "sft": sft_rows, "n_states_seen": n_states,
                               "n_train_questions": len(big["questions"])}, ensure_ascii=False))
    print(f"process pairs: {len(pairs_process)} | outcome pairs: {len(pairs_outcome)} | "
          f"sft rows: {len(sft_rows)} | states(seen): {n_states}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
