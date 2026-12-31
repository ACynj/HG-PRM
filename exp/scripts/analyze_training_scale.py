#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/analyze_training_scale.py — 审稿 R1-5: 扩大训练集 DPO / GRPO 结果汇总
读取 outputs/results_dpo_seeds.jsonl (model = dpo_big_<variant>_s<seed>) 与
     outputs/results_grpo_seeds.jsonl (model = grpo_<variant>_s<seed>),
按 variant 聚合 (mean±std over seeds): All / Seen / Held-out / Viol./q, 与 641 对的小数据结果对比.
"""
from __future__ import annotations

import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def agg(rows):
    n = len(rows)
    seen = [r for r in rows if r["split_comp"] == "seen"]
    held = [r for r in rows if r["split_comp"] == "heldout"]
    return {"all": 100 * sum(r["correct"] for r in rows) / n,
            "seen": 100 * sum(r["correct"] for r in seen) / len(seen),
            "held": 100 * sum(r["correct"] for r in held) / len(held),
            "viol": sum(r["type_violations"] for r in rows) / n}


def collect(path, prefix, anchored=False):
    """anchored=False: 模型名 {prefix}_<variant>_s<seed>;  anchored=True: {prefix}_<variant>_s<seed>_nll<α> (锚定 DPO)."""
    p = OUT / path
    if not p.exists():
        return {}
    by_model = defaultdict(list)
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            by_model[r["model"]].append(r)
    runs = defaultdict(list)
    for m, rows in by_model.items():
        mm = re.match(rf"{prefix}_(.+)_s(\d+)" + (r"_nll[\d.]+$" if anchored else r"$"), m)
        # *wf = 良构负例中间尝试, 不进汇总; 小集 (prefix dpo) 不能把 dpo_big_* 也吞进来
        if not mm or len(rows) < 160 or mm.group(1).endswith("wf") or (prefix == "dpo" and mm.group(1).startswith("big_")):
            continue
        runs[mm.group(1)].append(agg(rows))
    return runs


def summarize(runs):
    out = {}
    for var, rs in runs.items():
        out[var] = {k: (st.mean(r[k] for r in rs), st.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0)
                    for k in ["all", "seen", "held", "viol"]}
        out[var]["n_runs"] = len(rs)
    return out


def main():
    small_nll = summarize(collect("results_dpo_seeds.jsonl", "dpo", anchored=True))
    big = summarize(collect("results_dpo_seeds.jsonl", "dpo_big"))
    big_nll = summarize(collect("results_dpo_seeds.jsonl", "dpo_big", anchored=True))
    grpo = summarize(collect("results_grpo_seeds.jsonl", "grpo"))
    small = json.loads((OUT / "dpo_final_stats.json").read_text())
    small_sum = {}
    for var, key in [("outcome", "outcome"), ("process", "process"), ("combined", "combined")]:
        rs = small[key]
        small_sum[var] = {"all": (st.mean(r[0] for r in rs), st.stdev(r[0] for r in rs)),
                          "seen": (st.mean(r[1] for r in rs), st.stdev(r[1] for r in rs)),
                          "held": (st.mean(r[2] for r in rs), st.stdev(r[2] for r in rs)),
                          "viol": (st.mean(r[3] for r in rs), st.stdev(r[3] for r in rs)),
                          "n_runs": len(rs)}
    runs_by = {}
    runs_by.update({("DPO 641 pairs", k): [{"all": r[0], "seen": r[1], "held": r[2], "viol": r[3]} for r in v]
                    for k, v in small.items()})
    runs_by.update({("DPO 641 pairs +NLL", k): v for k, v in collect("results_dpo_seeds.jsonl", "dpo", anchored=True).items()})
    runs_by.update({("DPO big", k): v for k, v in collect("results_dpo_seeds.jsonl", "dpo_big").items()})
    runs_by.update({("DPO big +NLL", k): v for k, v in collect("results_dpo_seeds.jsonl", "dpo_big", anchored=True).items()})
    runs_by.update({("GRPO", k): v for k, v in collect("results_grpo_seeds.jsonl", "grpo").items()})
    SUM = {"DPO 641 pairs": small_sum, "DPO 641 pairs +NLL": small_nll, "DPO big": big, "DPO big +NLL": big_nll, "GRPO": grpo}
    # 组合泛化差距 gap = seen − held (论文既有的 seen/held-out 切分)
    for d in SUM.values():
        for v in d.values():
            v["gap"] = (v["seen"][0] - v["held"][0], float("nan"))
    res = {"dpo_small_641": small_sum, "dpo_small_641_nll": small_nll, "dpo_big": big, "dpo_big_nll": big_nll, "grpo": grpo,
           "generalization_gap_seen_minus_held": {lab: {k: v["gap"][0] for k, v in d.items()} for lab, d in SUM.items()}}
    (OUT / "training_scale_summary.json").write_text(json.dumps(res, indent=1))
    # 打印 (透明起见, 含每个 seed 的逐 run 值)
    print(f"{'config':28s} {'All':>12s} {'Seen':>12s} {'Held':>12s} {'Viol':>12s} {'Gap':>6s} runs   per-run (all/seen/held/viol)")
    for label, d in [("DPO 641 pairs", small_sum), ("DPO 641 pairs +NLL", small_nll), ("DPO big", big), ("DPO big +NLL", big_nll), ("GRPO", grpo)]:
        for var, v in d.items():
            gap = v["seen"][0] - v["held"][0]
            per = " ".join(f"{r['all']:.1f}/{r['seen']:.1f}/{r['held']:.1f}/{r['viol']:.2f}" for r in runs_by[(label, var)])
            print(f"{label + ' ' + var:28s} " + " ".join(
                f"{v[k][0]:5.1f}±{v[k][1]:4.1f}" for k in ["all", "seen", "held", "viol"]) + f"  {gap:5.1f}  {v['n_runs']}  {per}")


if __name__ == "__main__":
    main()
