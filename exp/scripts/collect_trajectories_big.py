#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/collect_trajectories_big.py — 审稿 R1-5: 为扩大训练集采集轨迹 (供 DPO 偏好对构建)
每题: greedy (T=0) ×1, 采样 (T=1.0) ×K, beam ×1  → outputs/results_train_big.jsonl
采样轨迹逐条单独落盘 (method="traj"), 以便 outcome 对按"所在轨迹最终对/错"配对。
用法: HGPRM_PROVIDER=local ... python3 scripts/collect_trajectories_big.py --k 6 --threads 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.kg_env import load_all  # noqa: E402
from symbolic.checker import Schema  # noqa: E402
from agents.policies import run_method, run_trajectory  # noqa: E402

OUT = ROOT / "outputs"
CFG = {"n_sample": 8, "k_propose": 4, "beam_width": 2, "alpha": 0.6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--data", default="questions_train_big.json")
    ap.add_argument("--tag", default="train_big")
    args = ap.parse_args()
    data = json.loads((ROOT / "data" / args.data).read_text())
    ents, cats, adj = load_all()
    schema = Schema(triples={tuple(t) for t in data["schema"]})
    qs = data["questions"]
    out_path = OUT / f"results_{args.tag}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r["method"], r["qid"], r.get("nonce", "")))
            except json.JSONDecodeError:
                pass
    jobs = []
    for q in qs:
        jobs.append(("greedy", q, ""))
        jobs.append(("beam", q, ""))
        for i in range(args.k):
            jobs.append(("traj", q, f"b{i}"))
    jobs = [j for j in jobs if (j[0], j[1]["qid"], j[2]) not in done]
    print(f"{len(jobs)} jobs (skipped {len(done)})")
    fout = open(out_path, "a", encoding="utf-8")

    def work(m, q, nonce):
        t0 = time.time()
        try:
            if m == "traj":
                correct, actions, env = run_trajectory(q, ents, cats, adj, schema, 1.0, nonce=nonce)
                res = {"correct": correct, "actions": actions, "final": env.ents[env.cur],
                       "n_llm_calls": q["hop"]}
            else:
                res = run_method(m, q, ents, cats, adj, schema, CFG)
        except Exception as e:  # noqa: BLE001
            return {"method": m, "qid": q["qid"], "nonce": nonce, "error": str(e)[:300]}
        return {"method": m, "qid": q["qid"], "nonce": nonce, "hop": q["hop"],
                "split_comp": q["split_comp"], "correct": bool(res["correct"]),
                "actions": res["actions"], "final": res.get("final"),
                "n_llm_calls": res.get("n_llm_calls", 0), "secs": round(time.time() - t0, 1)}

    n_done = 0
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = {ex.submit(work, m, q, nonce): (m, q, nonce) for (m, q, nonce) in jobs}
        for f in as_completed(futs):
            rec = f.result()
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 200 == 0:
                print(f"  {n_done}/{len(jobs)}", flush=True)
    fout.close()
    print(f"all done -> {out_path}")


if __name__ == "__main__":
    main()
