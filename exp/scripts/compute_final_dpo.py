#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compute_final_dpo.py — Table 11 终版重算 (R2[7])

数据源:
  - outputs/results_dpo_seeds.jsonl  (s/v 系列; 本脚本只取 plain s 系列)
  - orig 系列来自 eval_dpo_v3.log (人工核验: outcome 79.4/84.7/64.3/0.40,
    process 51.9/51.7/52.4/0.49, combined 83.8/87.3/73.8/0.29)
输出: 每变体 All/Seen/Held-out/Viol 的 mean±std + 相对降幅声明。
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIG = {
    "outcome": (79.4, 84.7, 64.3, 0.40),
    "process": (51.9, 51.7, 52.4, 0.49),
    "combined": (83.8, 87.3, 73.8, 0.29),
}


def main():
    recs = [json.loads(l) for l in
            (ROOT / "outputs" / "results_dpo_seeds.jsonl").read_text()
            .splitlines()]
    by = defaultdict(dict)
    for r in recs:
        by[r["model"]][r["qid"]] = r

    def stats(model):
        rows = list(by[model].values())
        n = len(rows)
        acc = 100 * sum(r["correct"] for r in rows) / n
        se = [r for r in rows if r["split_comp"] == "seen"]
        he = [r for r in rows if r["split_comp"] == "heldout"]
        sa = 100 * sum(r["correct"] for r in se) / len(se)
        ha = 100 * sum(r["correct"] for r in he) / len(he)
        vi = sum(r["type_violations"] for r in rows) / n
        return acc, sa, ha, vi

    table = {}
    for var, seeds in [
        ("outcome", ["orig", "s4", "s5", "s6", "s7"]),
        ("process", ["orig", "s4", "s5", "s6", "s7"]),
        ("combined", ["orig", "s1", "s2", "s3", "s4", "s5"]),
    ]:
        runs = []
        for s in seeds:
            if s == "orig":
                runs.append(ORIG[var])
            else:
                runs.append(stats(f"dpo_{var}_{s}"))
        table[var] = runs
        print(f"--- {var} ({len(runs)} runs) ---")
        for s, r in zip(seeds, runs):
            print(f"  {s:5s} All={r[0]:5.1f} seen={r[1]:5.1f} "
                  f"held={r[2]:5.1f} viol={r[3]:.2f}")
        for i, name in enumerate(["All", "Seen", "Held", "Viol"]):
            vals = [r[i] for r in runs]
            print(f"  mean {name}={statistics.mean(vals):.2f}"
                  f"±{statistics.stdev(vals):.2f}")

    vo = statistics.mean(r[3] for r in table["outcome"])
    vp = statistics.mean(r[3] for r in table["process"])
    vc = statistics.mean(r[3] for r in table["combined"])
    print(f"\nviol reduction: union vs outcome "
          f"{100*(vo-vc)/vo:.1f}% ({vo:.3f}->{vc:.3f}); "
          f"vs process {100*(vp-vc)/vp:.1f}% ({vp:.3f}->{vc:.3f})")
    out = ROOT / "outputs" / "dpo_final_stats.json"
    out.write_text(json.dumps(
        {k: [list(r) for r in v] for k, v in table.items()},
        ensure_ascii=False, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
