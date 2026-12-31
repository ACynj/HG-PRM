#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/analyze_webqsp_ft.py — 公平微调对比的结果汇总 (WebQSP, 同一 168 题, ordering seed 0)
配置 (标签, results tag):
  Qwen2.5-7B 零样本           webqsp               (greedy / beam=HG-PRM)
  Qwen2.5-7B SFT (LoRA)       webqsp_sft
  Qwen2.5-7B SFT (全参数)     webqsp_sft_full
  Llama-3.1-8B 零样本         webqsp_llama3_zs
  Llama-3.1-8B SFT (LoRA)     webqsp_sft_llama3
  Llama-2-7B-chat 零样本      webqsp_llama2_zs        (RoG 的基座)
  Llama-2-7B-chat SFT (LoRA)  webqsp_sft_llama2
  Llama-2-7B-chat SFT (全参数) webqsp_sft_full_llama2
指标与论文 Table (tab:rog) 相同: lenient = 路径上任一访问实体 ∈ 答案集; strict = 最终实体 ∈ 答案集;
viol/q; calls/q. McNemar 精确检验: 每个 SFT 策略 vs 同基座零样本; SFT+HG-PRM vs RoG (lenient 对 union, strict 对 majority).
输出 outputs/webqsp_ft_summary.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CONFIGS = [("Qwen2.5-7B zero-shot", "webqsp"), ("Qwen2.5-7B SFT-LoRA", "webqsp_sft"),
           ("Qwen2.5-7B SFT-full", "webqsp_sft_full"), ("Llama-3.1-8B zero-shot", "webqsp_llama3_zs"),
           ("Llama-3.1-8B SFT-LoRA", "webqsp_sft_llama3"), ("Llama-2-7B-chat zero-shot (RoG's base)", "webqsp_llama2_zs"),
           ("Llama-2-7B-chat SFT-LoRA", "webqsp_sft_llama2"), ("Llama-2-7B-chat SFT-full (RoG's regime)", "webqsp_sft_full_llama2"),
           ("FAIR: Llama-2 zero-shot, same subgraph", "webqsp_fair_llama2_zs"),
           ("FAIR: Llama-2 SFT-full, ALL train q, same subgraph", "webqsp_fair_sft_llama2")]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(tag):
    dd = {}
    p = OUT / f"results_{tag}.jsonl"
    if not p.exists():
        return dd
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if "error" not in r:
                dd[(r["method"], r["qid"])] = r
    return dd


def metrics(rows, qans):
    n = len(rows)
    exact = sum(1 for r in rows if str(r.get("final", "")) in qans.get(r["qid"], []))
    return {"n": n, "lenient": round(100 * sum(r["correct"] for r in rows) / n, 1),
            "strict": round(100 * exact / n, 1),
            "viol": round(sum(r["type_violations"] for r in rows) / n, 3),
            "calls": round(sum(r["n_llm_calls"] for r in rows) / n, 2)}


def main():
    qans = {q["qid"]: q["answers"] for q in json.loads(
        (ROOT / "data" / "questions_webqsp.json").read_text())["questions"]}
    rog = json.loads((OUT / "rog_eval_plan_168.json").read_text())
    res = {"rog_reference": {k: rog["summary"][k] for k in ("rog_union_rogmetric", "rog_majority_rogmetric", "n")},
           "configs": {}, "mcnemar": {}}
    data = {}
    for label, tag in CONFIGS:
        dd = load(tag)
        data[tag] = dd
        for m in ("greedy", "masked", "beam"):
            rows = [r for (mm, qid), r in dd.items() if mm == m and qid in qans]
            if len(rows) >= 20:
                res["configs"].setdefault(label, {})[m] = metrics(rows, qans)
    # McNemar: SFT 策略 vs 同基座零样本 (同方法)
    for ft_tag, zs_tag in [("webqsp_sft", "webqsp"), ("webqsp_sft_full", "webqsp"), ("webqsp_sft_llama3", "webqsp_llama3_zs"),
                           ("webqsp_sft_llama2", "webqsp_llama2_zs"), ("webqsp_sft_full_llama2", "webqsp_llama2_zs"),
                           ("webqsp_fair_sft_llama2", "webqsp_fair_llama2_zs")]:
        for m in ("greedy", "beam"):
            common = [q for q in qans if (m, q) in data.get(ft_tag, {}) and (m, q) in data.get(zs_tag, {})]
            if len(common) >= 20:
                b = sum(1 for q in common if data[ft_tag][(m, q)]["correct"] and not data[zs_tag][(m, q)]["correct"])
                c = sum(1 for q in common if data[zs_tag][(m, q)]["correct"] and not data[ft_tag][(m, q)]["correct"])
                res["mcnemar"][f"{ft_tag}_{m}_vs_{zs_tag}_{m}"] = {"b": b, "c": c, "p": mcnemar(b, c), "n": len(common)}
    # SFT + HG-PRM vs RoG (同题): lenient(visit) vs RoG union; strict(final) vs RoG majority
    rp = {r["id"]: r for r in rog["per_question"]}
    for ft_tag in ("webqsp_sft", "webqsp_sft_full", "webqsp_sft_llama3", "webqsp_sft_llama2", "webqsp_sft_full_llama2",
                   "webqsp_fair_sft_llama2", "webqsp_fair_llama2_zs"):
        for crit, key in [("lenient", "rog_union_rogmetric"), ("strict", "rog_majority_rogmetric")]:
            common = [q for q in qans if ("beam", q) in data.get(ft_tag, {}) and q in rp]
            if len(common) < 20:
                continue
            def ours(q):
                r = data[ft_tag][("beam", q)]
                return r["correct"] if crit == "lenient" else str(r.get("final", "")) in qans[q]
            b = sum(1 for q in common if ours(q) and not rp[q][key])
            c = sum(1 for q in common if rp[q][key] and not ours(q))
            res["mcnemar"][f"{ft_tag}_beam_{crit}_vs_rog_{key}"] = {"b": b, "c": c, "p": mcnemar(b, c), "n": len(common)}
    # 同一策略内: +HG-PRM vs greedy (lenient 与 strict 两种口径)
    for tag in ("webqsp", "webqsp_sft", "webqsp_sft_full", "webqsp_llama3_zs", "webqsp_sft_llama3",
                "webqsp_llama2_zs", "webqsp_sft_llama2", "webqsp_sft_full_llama2",
                "webqsp_fair_llama2_zs", "webqsp_fair_sft_llama2"):
        for meth, key in (("beam", "hgprm"), ("masked", "masked")):
            for crit in ("lenient", "strict"):
                common = [q for q in qans if (meth, q) in data.get(tag, {}) and ("greedy", q) in data.get(tag, {})]
                if len(common) < 20:
                    continue
                def hit(m, q):
                    r = data[tag][(m, q)]
                    return r["correct"] if crit == "lenient" else str(r.get("final", "")) in qans[q]
                b_ = sum(1 for q in common if hit(meth, q) and not hit("greedy", q))
                c_ = sum(1 for q in common if hit("greedy", q) and not hit(meth, q))
                res["mcnemar"][f"{tag}_{key}_vs_greedy_{crit}"] = {"b": b_, "c": c_, "p": mcnemar(b_, c_), "n": len(common)}
    (OUT / "webqsp_ft_summary.json").write_text(json.dumps(res, indent=1))
    print(f"{'':44s} {'Lenient':>8s} {'Strict':>7s} {'Viol/q':>7s} {'Calls/q':>8s} {'n':>5s}")
    NAME = {"greedy": "greedy", "beam": "HG-PRM (beam)", "masked": "+masking (greedy)"}
    for label, _ in CONFIGS:
        d = res["configs"].get(label, {})
        for m in ("greedy", "masked", "beam"):
            if m in d:
                v = d[m]
                print(f"{label + ' ' + NAME[m]:44s} {v['lenient']:8.1f} {v['strict']:7.1f} {v['viol']:7.3f} {v['calls']:8.2f} {v['n']:5d}")
    r = res["rog_reference"]
    print(f"{'RoG-7B (official; Llama-2-7B full-FT, plan-then-ground)':44s} {r['rog_union_rogmetric']:8.1f} {r['rog_majority_rogmetric']:7.1f}")
    for k, v in res["mcnemar"].items():
        print(f"McNemar {k}: +{v['b']}/-{v['c']} p={v['p']:.2e} (n={v['n']})")


if __name__ == "__main__":
    main()
