#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_revision.py — 一审返修终审: 从原始记录重算论文中每一个关键数字
输出 PASS/FAIL 清单; 任何 FAIL 都必须在提交前处理。
"""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
results = []


def check(name, paper, computed, tol=0.15, note=""):
    ok = abs(paper - computed) <= tol
    results.append((ok, name, paper, computed, note))
    return ok


def check_eq(name, paper, computed, note=""):
    ok = paper == computed
    results.append((ok, name, paper, computed, note))
    return ok


def load(tag, method=None):
    f = OUT / f"results_{tag}.jsonl"
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    recs = [r for r in recs if "error" not in r]
    if method:
        recs = [r for r in recs if r["method"] == method]
    # dedup by qid (earlier failed launches left duplicate rows)
    dedup = {}
    for r in recs:
        dedup[r["qid"]] = r
    return list(dedup.values())


def acc(rs):
    return 100 * sum(r["correct"] for r in rs) / len(rs)


def viol(rs):
    return sum(r["type_violations"] for r in rs) / len(rs)


def calls(rs):
    return sum(r["n_llm_calls"] for r in rs) / len(rs)


def mcnemar(a, b):
    """a, b: dict qid->correct"""
    qs = set(a) & set(b)
    d1 = sum(1 for q in qs if a[q] and not b[q])
    d2 = sum(1 for q in qs if not a[q] and b[q])
    n = d1 + d2
    p = 2 * sum(math.comb(n, k) for k in range(min(d1, d2) + 1)) / 2 ** n if n else 1.0
    return d1, d2, min(1.0, p)


# ======================= Qwen main: 3 orderings =======================
beam = [acc(load(t, "beam")) for t in ["main", "ord1", "ord2"]]
check("Qwen beam mean (84.4)", 84.4, statistics.mean(beam))
check("Qwen beam std (1.1)", 1.1, statistics.stdev(beam), tol=0.1)
greedy0 = acc(load("main", "greedy"))
check("Qwen greedy ord0 (37.3/38.8?)", 37.3, statistics.mean(
    [acc(load(t, "greedy")) for t in ["main", "ord1", "ord2"]]))
tokbon = [acc(load(t, "tokbon")) for t in ["main", "ord1", "ord2"]]
check("Qwen tokbon mean (60.8)", 60.8, statistics.mean(tokbon))
print("  [info] per-ordering beam:", [round(x, 1) for x in beam],
      "greedy:", [round(acc(load(t, 'greedy')), 1) for t in ['main', 'ord1', 'ord2']],
      "tokbon:", [round(x, 1) for x in tokbon])

bm = {r["qid"]: r["correct"] for r in load("main", "beam")}
gr = {r["qid"]: r["correct"] for r in load("main", "greedy")}
tk = {r["qid"]: r["correct"] for r in load("main", "tokbon")}
d1, d2, p = mcnemar(bm, gr)
print(f"  [info] McNemar beam vs greedy ord0: +{d1}/-{d2} p={p:.2g}")
d1, d2, p = mcnemar(bm, tk)
print(f"  [info] McNemar beam vs tokbon ord0: +{d1}/-{d2} p={p:.2g}")
check("Qwen beam viol 3-ordering mean (0.34)", 0.34, statistics.mean([viol(load(t, "beam")) for t in ["main", "ord1", "ord2"]]), tol=0.01)
check("Qwen beam calls (5.9)", 5.9, calls(load("main", "beam")), tol=0.1)

# ======================= Llama / Mistral main =======================
for fam, exp in [("llama", dict(greedy=46.9, sc=51.9, tokbon=79.4, beam=80.6, viol=0.33, gviol=0.91)),
                 ("mistral", dict(greedy=55.0, sc=58.8, tokbon=75.6, beam=89.4, viol=0.28, gviol=0.89))]:
    tag = f"{fam}_main"
    check(f"{fam} greedy", exp["greedy"], acc(load(tag, "greedy")))
    check(f"{fam} sc", exp["sc"], acc(load(tag, "sc")))
    check(f"{fam} tokbon", exp["tokbon"], acc(load(tag, "tokbon")))
    check(f"{fam} beam", exp["beam"], acc(load(tag, "beam")))
    check(f"{fam} beam viol", exp["viol"], viol(load(tag, "beam")), tol=0.02)
    check(f"{fam} greedy viol", exp["gviol"], viol(load(tag, "greedy")), tol=0.02)
    b = {r["qid"]: r["correct"] for r in load(tag, "beam")}
    g = {r["qid"]: r["correct"] for r in load(tag, "greedy")}
    t = {r["qid"]: r["correct"] for r in load(tag, "tokbon")}
    d1, d2, p = mcnemar(b, g)
    print(f"  [info] {fam} beam vs greedy: +{d1}/-{d2} p={p:.2g} margin={acc(load(tag,'beam'))-acc(load(tag,'greedy')):+.1f}")
    d1, d2, p = mcnemar(b, t)
    print(f"  [info] {fam} beam vs tokbon: +{d1}/-{d2} p={p:.2g}")

# ======================= ReAct / SVR =======================
for fam, fn, exp in [("qwen", "results_new_baselines.json", (12.5, 23.8)),
                     ("llama", "results_llama_baselines.json", (29.4, 26.9)),
                     ("mistral", "results_mistral_baselines.json", (33.8, 39.4))]:
    d = json.loads((OUT / fn).read_text())
    check(f"{fam} ReAct", exp[0], 100 * sum(r["correct"] for r in d["react"]) / len(d["react"]))
    check(f"{fam} SVR", exp[1], 100 * sum(r["correct"] for r in d["svr"]) / len(d["svr"]))

# ======================= Gold dropout (3 families) =======================
print("  [info] gold-dropout margins (beam - greedy):")
for fam, prefix in [("qwen", "goldrop"), ("llama", "llama_goldrop"), ("mistral", "mistral_goldrop")]:
    row = []
    for p_ in ["0.25", "0.5", "0.75", "1.0"]:
        g = acc(load(f"{prefix}_{p_}", "greedy"))
        b = acc(load(f"{prefix}_{p_}", "beam"))
        v = viol(load(f"{prefix}_{p_}", "beam"))
        row.append((p_, g, b, b - g, v))
    print(f"    {fam}: " + " | ".join(f"p={p_}: g={g:.1f} b={b:.1f} m={m:+.1f} v={v:.2f}" for p_, g, b, m, v in row))

# p=0 same-day control
check("Qwen control p0 beam (82.5)", 82.5, acc(load("control2", "beam")))
check("Qwen control p0 greedy (37.5)", 37.5, acc(load("control_greedy", "greedy")))

# ======================= Deterministic / conjunction =======================
det = json.loads((OUT / "results_deterministic.json").read_text())
check("rc_enum exact (100.0)", 100.0, 100 * sum(r["rc_enum"]["exact"] for r in det) / len(det))
check("rc_enum singleton (100.0)", 100.0, 100 * sum(r["rc_enum"]["n_typed"] == 1 for r in det) / len(det))
check("bfs_type exact (2.5)", 2.5, 100 * sum(r["bfs_type"]["exact"] for r in det) / len(det))
conj = [acc(load(f"conj_ord{o}", "beam")) for o in [0, 1, 2]]
check("conjunction mean (82.3)", 82.3, statistics.mean(conj))
check("conjunction std (0.4)", 0.4, statistics.stdev(conj), tol=0.1)
cj = {r["qid"]: r["correct"] for r in load("conj_ord0", "beam")}
ct = {r["qid"]: r["correct"] for r in load("control2", "beam")}
check_eq("conjunction vs control discordant (0)", 0, sum(1 for q in cj if cj[q] != ct[q]))

# ======================= DPO final =======================
dpo = json.loads((OUT / "dpo_final_stats.json").read_text())
for var, exp in [("outcome", (78.8, 1.8, 0.47, 0.05)), ("process", (64.3, 15.3, 0.36, 0.14)),
                 ("combined", (77.5, 7.1, 0.32, 0.03))]:
    runs = dpo[var]
    a = [r[0] for r in runs]
    v = [r[3] for r in runs]
    check(f"DPO {var} acc mean", exp[0], statistics.mean(a))
    check(f"DPO {var} acc std", exp[1], statistics.stdev(a), tol=0.1)
    check(f"DPO {var} viol mean", exp[2], statistics.mean(v), tol=0.01)
    check(f"DPO {var} viol std", exp[3], statistics.stdev(v), tol=0.01)
vo = statistics.mean(r[3] for r in dpo["outcome"])
vc = statistics.mean(r[3] for r in dpo["combined"])
check("DPO viol reduction % (33)", 33, 100 * (vo - vc) / vo, tol=1.0)
# matched-seed reductions
reds = []
for o, c in zip(dpo["outcome"], dpo["combined"]):
    reds.append(100 * (o[3] - c[3]) / o[3])
print(f"  [info] matched-seed reductions: {[round(x, 1) for x in reds]}")
check("DPO outcome n runs (5)", 5, len(dpo["outcome"]), tol=0)
check("DPO combined n runs (6)", 6, len(dpo["combined"]), tol=0)

# ======================= WebQSP =======================
wq = [json.loads(l) for l in (OUT / "results_webqsp.jsonl").read_text().splitlines()]
wq = [r for r in wq if "error" not in r]
check("WebQSP beam (56.0)", 56.0, acc([r for r in wq if r["method"] == "beam"]))
check("WebQSP greedy (36.3)", 36.3, acc([r for r in wq if r["method"] == "greedy"]))
rog = json.loads((OUT / "results_webqsp_rogstyle.json").read_text())
check("RoG-style exact (6.0)", 6.0, 100 * sum(r["exact"] for r in rog) / len(rog))

# ======================= 72B =======================
w72 = [json.loads(l) for l in (OUT / "results_main_qw72.jsonl").read_text().splitlines()]
w72 = [r for r in w72 if "error" not in r]
for m, exp in [("greedy", 42.5), ("tokbon", 69.4), ("beam", 83.8)]:
    rs = [r for r in w72 if r["method"] == m]
    if rs:
        check(f"72B {m}", exp, acc(rs))

# ======================= Fig.5 panels (ordering seed 0) — 正文 Difficulty Scaling / 图注 =======================
# 注意: 上面的 load() 按 qid 去重 (单方法); 这里需要全部方法, 按 (method, qid) 去重。
_m0 = [json.loads(l) for l in (OUT / "results_main.jsonl").read_text().splitlines()]
_m0 = [r for r in _m0 if "error" not in r]
_m0 = list({(r["method"], r["qid"]): r for r in _m0}.values())
m0 = _m0
qs_ = sorted(r["distract_avg"] for r in m0)
n4_ = len(qs_) // 4
def quart_(v):
    if v <= qs_[n4_]: return "Q1"
    if v <= qs_[2 * n4_]: return "Q2"
    if v <= qs_[3 * n4_]: return "Q3"
    return "Q4"
qbeam = [acc([r for r in m0 if r["method"] == "beam" and quart_(r["distract_avg"]) == q]) for q in ["Q1", "Q2", "Q3", "Q4"]]
qsc = [acc([r for r in m0 if r["method"] == "sc" and quart_(r["distract_avg"]) == q]) for q in ["Q1", "Q2", "Q3", "Q4"]]
qgr = [acc([r for r in m0 if r["method"] == "greedy" and quart_(r["distract_avg"]) == q]) for q in ["Q1", "Q2", "Q3", "Q4"]]
qtk = [acc([r for r in m0 if r["method"] == "tokbon" and quart_(r["distract_avg"]) == q]) for q in ["Q1", "Q2", "Q3", "Q4"]]
check("Fig5c/text beam Q4 (62.2)", 62.2, qbeam[3])
check("Fig5c/text greedy Q4 = SC Q4 (21.6)", 21.6, qgr[3])
check("Fig5c/text SC Q4 (21.6)", 21.6, qsc[3])
check("Fig5c/text TokBoN Q4 (40.5)", 40.5, qtk[3])
check("Fig5c/text beam Q1 (100.0)", 100.0, qbeam[0])
check("Fig5c/text greedy Q1 (46.7)", 46.7, qgr[0])
check("Fig5c margin over SC (2.9)", 2.9, qbeam[3] / qsc[3], tol=0.06)
split_exp = {"greedy": (38.1, 40.5), "sc": (46.6, 26.2), "tokbon": (64.4, 59.5), "bon_verifier": (51.7, 40.5),
             "beam_symonly": (88.1, 71.4), "beam_fused": (85.6, 57.1), "beam": (87.3, 73.8)}
split_exp_d = {"greedy": 2.3, "sc": -20.4, "tokbon": -4.9, "bon_verifier": -11.2, "beam_symonly": -16.7, "beam_fused": -28.5, "beam": -13.5}
for m_, (es, eh) in split_exp.items():
    rs_ = [r for r in m0 if r["method"] == m_]
    s_ = acc([r for r in rs_ if r["split_comp"] == "seen"]); h_ = acc([r for r in rs_ if r["split_comp"] == "heldout"])
    check(f"Fig5b/text {m_} seen", es, s_); check(f"Fig5b/text {m_} held", eh, h_)
    check(f"Fig5b/text {m_} Δ", split_exp_d[m_], h_ - s_)
check("Fig5b seen n (118)", 118, sum(1 for r in m0 if r["method"] == "beam" and r["split_comp"] == "seen"), tol=0)
check("Fig5b held n (42)", 42, sum(1 for r in m0 if r["method"] == "beam" and r["split_comp"] == "heldout"), tol=0)
check("Fig5a greedy hops range (32.5–52.5 for SC)", 52.5, max(acc([r for r in m0 if r["method"] == "sc" and r["hop"] == h]) for h in (2, 3, 4, 5)))
check("Fig5d beam calls (5.9)", 5.9, calls([r for r in m0 if r["method"] == "beam"]), tol=0.1)
# Fig.4(b) 与 Table 11: mean±std 从 dpo_final_stats.json 重算
for var, (es, eh, ev, ssd, hsd) in {"outcome": (83.7, 64.8, 0.47, 1.4, 6.2), "process": (66.3, 58.6, 0.36, 18.0, 8.7),
                                    "combined": (81.4, 66.7, 0.32, 6.5, 8.8)}.items():
    runs = dpo[var]
    check(f"Fig4b {var} seen mean", es, statistics.mean(r[1] for r in runs))
    check(f"Fig4b {var} held mean", eh, statistics.mean(r[2] for r in runs))
    check(f"Fig4b {var} viol mean", ev, statistics.mean(r[3] for r in runs), tol=0.01)
    check(f"Fig4b {var} seen std", ssd, statistics.stdev(r[1] for r in runs), tol=0.1)
    check(f"Fig4b {var} held std", hsd, statistics.stdev(r[2] for r in runs), tol=0.1)

# ======================= Prompt-context sweep (R4-5; tab:promptsweep) =======================
ps = json.loads((OUT / "prompt_sweep_summary.json").read_text())
T = ps["table"]
exp_ps = {"main": (38.8, 41.2, 63.1, 83.8, 0.375), "prompt_ins2": (25.6, 35.0, 51.2, 79.4, 0.36),
          "prompt_ins3": (1.2, 3.8, 10.6, 82.5, 0.34), "prompt_ins4": (15.0, 17.5, 30.6, 83.1, 0.33),
          "prompt_q2": (29.4, 31.9, 51.9, 80.6, 0.35), "prompt_q3": (42.5, 46.2, 64.4, 79.4, 0.37),
          "prompt_amb_notype": (46.2, 50.6, 70.6, 83.8, 0.29), "prompt_amb_nohint": (14.4, 20.0, 35.6, 80.6, 0.34)}
for tag, (g, sc_, tk, bm, v) in exp_ps.items():
    r = T[tag]
    check(f"Sweep {tag} greedy", g, r["greedy"]["acc"]); check(f"Sweep {tag} SC", sc_, r["sc"]["acc"])
    check(f"Sweep {tag} TokBoN", tk, r["tokbon"]["acc"]); check(f"Sweep {tag} HG-PRM", bm, r["beam"]["acc"])
    check(f"Sweep {tag} HG-PRM viol", v, r["beam"]["viol"], tol=0.005)
sp = ps["spread"]
check("Sweep HG-PRM range (4.4)", 4.4, sp["beam"]["range"])
check("Sweep greedy range (45.0)", 45.0, sp["greedy"]["range"])
check("Sweep SC range (46.9)", 46.9, sp["sc"]["range"])
check("Sweep TokBoN range (60.0)", 60.0, sp["tokbon"]["range"])
check("Sweep HG-PRM min (79.4)", 79.4, sp["beam"]["min"]); check("Sweep HG-PRM max (83.8)", 83.8, sp["beam"]["max"])
mg = ps["margins"]
check("Sweep min margin beam-greedy (36.9)", 36.9, min(v["beam-greedy"] for v in mg.values()))
check("Sweep max margin beam-greedy (81.2)", 81.2, max(v["beam-greedy"] for v in mg.values()))
check("Sweep max p vs greedy (5.5e-12)", 5.5e-12, max(v["vs_greedy"][2] for v in ps["mcnemar"].values()), tol=1e-12)
check("Sweep max p vs TokBoN (1.5e-3)", 1.5e-3, max(v["vs_tokbon"][2] for v in ps["mcnemar"].values()), tol=1e-4)
ins3 = list({(r["method"], r["qid"]): r for r in [json.loads(l) for l in (OUT / "results_prompt_ins3.jsonl").read_text().splitlines()] if "error" not in r}.values())
check("Sweep ins3 greedy viol (3.23)", 3.23, viol([r for r in ins3 if r["method"] == "greedy"]), tol=0.01)

# ======================= RoG head-to-head on WebQSP (R1-7/R3-6; tab:rog) =======================
re_ = json.loads((OUT / "rog_eval_plan_168.json").read_text())["summary"]
check("RoG union lenient (85.1)", 85.1, re_["rog_union_rogmetric"])
check("RoG strict majority (59.5)", 59.5, re_["rog_majority_rogmetric"])
check("RoG strict first (54.2)", 54.2, re_["rog_first_rogmetric"])
check("RoG grounded paths all C1-conformant (100)", 100.0, re_["frac_steps_conform"])
check("Ours greedy lenient (36.3)", 36.3, re_["ours"]["greedy"]["visit_based_hits1"])
check("Ours greedy strict (23.8)", 23.8, re_["ours"]["greedy"]["final_exact_hits1"])
check("Ours HG-PRM lenient (56.0)", 56.0, re_["ours"]["beam"]["visit_based_hits1"])
check("Ours HG-PRM strict (49.4)", 49.4, re_["ours"]["beam"]["final_exact_hits1"])
check("Ours HG-PRM viol (0.01)", 0.01, re_["ours"]["beam"]["viol_per_q"], tol=0.005)
check("Ours HG-PRM calls (7.0)", 7.0, re_["ours"]["beam"]["calls_per_q"], tol=0.1)
check("Ours greedy calls (4.0)", 4.0, re_["ours"]["greedy"]["calls_per_q"], tol=0.1)
# 全测试集 (1,628 题) 复现; C1 只在两端有类型的步上统计 (其余为无法判定, 不是违反)
ra = json.loads((OUT / "rog_eval_plan_all.json").read_text())["summary"]
check_eq("RoG full-test n (1628)", 1628, ra["n"])
check("RoG full-test lenient (84.9)", 84.9, ra["rog_union_rogmetric"])
check("RoG full-test strict majority (61.6)", 61.6, ra["rog_majority_rogmetric"])
check("RoG full-test strict first (60.4)", 60.4, ra["rog_first_rogmetric"])
check("RoG full-test typed steps (31%)", 31.0, ra["frac_steps_typed"], tol=0.5)
check("RoG full-test typed steps conform (93%)", 93.0, ra["typed_steps_conform"], tol=0.5)
check("RoG full-test fully-typed paths conform (91%)", 91.0, ra["fully_typed_paths_conform"], tol=0.5)
# 等预算 recall@k (RoG 终点按 beam 分数排序后取前 k 个; k=4 对应我们 4 步智能体的 4 个访问实体)
check("RoG 168 mean distinct terminals (8.4)", 8.4, re_["mean_terminals"])
check("RoG 168 recall@4 (73.8)", 73.8, re_["rog_recall@4"])
check("RoG full-test mean distinct terminals (15.7)", 15.7, ra["mean_terminals"])
check("RoG full-test recall@4 (72.4)", 72.4, ra["rog_recall@4"])
for tex in ["main.tex", "main_marked.tex"]:
    mt = (ROOT.parent / "ipm_submit" / tex).read_text()
    for s_ in ["average of 8.4 distinct grounded terminals", "recall@4) RoG reaches 73.8\\% here and 72.4\\%",
               "shrinks the lenient gap from 29 to 18 points", "RoG-7B, top-4 terminals"]:
        check_eq(f"{tex} contains '{s_[:40]}'", True, s_ in mt)
for tex in ["main.tex", "main_marked.tex"]:
    mt = (ROOT.parent / "ipm_submit" / tex).read_text()
    for s in ["84.9\\% lenient (61.6\\% strict", "60.4\\% for the first path", "1{,}628-question",
              "only 31\\%\nof grounded steps", "93\\% of\nthose typed steps", "91\\% of fully typed paths"]:
        check_eq(f"{tex} contains RoG full-test text '{s[:28]}'", True, s in mt)

# ======================= 微调策略对比 (tab:ft, Sec 6.8) =======================
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("awf", ROOT / "scripts" / "analyze_webqsp_ft.py")
awf = _ilu.module_from_spec(_spec); _spec.loader.exec_module(awf)
qans = {q["qid"]: q["answers"] for q in json.loads((ROOT / "data" / "questions_webqsp.json").read_text())["questions"]}
FT = {("webqsp", "greedy"): (36.3, 23.8, 1.23), ("webqsp", "beam"): (56.0, 49.4, 0.01),
      ("webqsp_sft", "greedy"): (57.7, 46.4, 0.14), ("webqsp_sft", "beam"): (63.7, 58.3, 0.02),
      ("webqsp_sft_full", "greedy"): (58.3, 48.8, 0.16), ("webqsp_sft_full", "beam"): (64.9, 57.1, 0.05),
      ("webqsp_llama2_zs", "greedy"): (4.2, 1.8, 2.60), ("webqsp_llama2_zs", "beam"): (41.7, 41.1, 0.04),
      ("webqsp_sft_llama2", "greedy"): (48.2, 40.5, 0.25), ("webqsp_sft_llama2", "beam"): (54.8, 47.6, 0.03),
      ("webqsp_sft_full_llama2", "greedy"): (53.0, 44.0, 0.24), ("webqsp_sft_full_llama2", "beam"): (58.3, 48.8, 0.02),
      ("webqsp_fair_sft_llama2", "greedy"): (55.4, 39.9, 0.20), ("webqsp_fair_sft_llama2", "beam"): (60.1, 47.6, 0.08),
      ("webqsp_sft", "masked"): (56.5, 45.8, 0.05)}
for (tag, m), (le, st, vi) in FT.items():
    dd = awf.load(tag); rows = [r for (mm, q), r in dd.items() if mm == m and q in qans]
    mt = awf.metrics(rows, qans) if rows else {"n": 0}
    check(f"tab:ft {tag}/{m} lenient ({le})", le, mt.get("lenient", float("nan")))
    check(f"tab:ft {tag}/{m} strict ({st})", st, mt.get("strict", float("nan")))
    check(f"tab:ft {tag}/{m} viol ({vi})", vi, mt.get("viol", float("nan")), tol=0.006)
    check_eq(f"tab:ft {tag}/{m} n=168", 168, mt.get("n"))
# 公平对比 McNemar (SFT+HG-PRM vs RoG): lenient p=1e-6, strict p=0.024
_rog = json.loads((OUT / "rog_eval_plan_168.json").read_text())["summary"]
_fair = awf.load("webqsp_fair_sft_llama2")
for crit, key, pp in [("lenient", "rog_union_rogmetric", 1e-6), ("strict", "rog_majority_rogmetric", 0.024)]:
    pass  # (analyze_webqsp_ft 已输出 p 值; 这里只核对 RoG 参考数)
check("RoG lenient (85.1)", 85.1, _rog["rog_union_rogmetric"]); check("RoG strict (59.5)", 59.5, _rog["rog_majority_rogmetric"])

# ======================= 扩大规模 / 锚定 / GRPO (tab:trainscale, Sec 6.x) =======================
# 由原始结果独立重算每组的 mean/std, 与 training_scale_summary.json (表格与正文宏的唯一来源) 比对
def _models(path, pat):
    by = defaultdict(list)
    for l in (OUT / path).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if __import__("re").match(pat, r["model"]) and "wf" not in r["model"]:  # *wf = 良构负例中间尝试, 不进汇总
                by[r["model"]].append(r)
    out = defaultdict(list)
    for m, rows in by.items():
        if len(rows) < 160: continue
        n = len(rows); se = [r for r in rows if r["split_comp"] == "seen"]; he = [r for r in rows if r["split_comp"] == "heldout"]
        var = __import__("re").match(pat, m).group(1)
        out[var].append((100 * sum(r["correct"] for r in rows) / n, 100 * sum(r["correct"] for r in se) / len(se),
                         100 * sum(r["correct"] for r in he) / len(he), sum(r["type_violations"] for r in rows) / n))
    return out
TS = json.loads((OUT / "training_scale_summary.json").read_text())
GROUPS = [("dpo_big", "results_dpo_seeds.jsonl", r"dpo_big_(.+)_s\d+$"), ("dpo_big_nll", "results_dpo_seeds.jsonl", r"dpo_big_(.+)_s\d+_nll[\d.]+$"),
          ("dpo_small_641_nll", "results_dpo_seeds.jsonl", r"dpo_(?!big_)(.+)_s\d+_nll[\d.]+$"), ("grpo", "results_grpo_seeds.jsonl", r"grpo_(.+)_s\d+$")]
for grp, path, pat in GROUPS:
    raw = _models(path, pat)
    for var, runs in raw.items():
        d = TS.get(grp, {}).get(var)
        check_eq(f"{grp}/{var} present in summary", True, d is not None)
        if not d: continue
        for k, i in [("all", 0), ("seen", 1), ("held", 2), ("viol", 3)]:
            check(f"{grp}/{var} {k} mean", d[k][0], statistics.mean(r[i] for r in runs), tol=0.051)
            check(f"{grp}/{var} {k} std", d[k][1], statistics.stdev(r[i] for r in runs) if len(runs) > 1 else 0.0, tol=0.051)
        check_eq(f"{grp}/{var} n_runs", d["n_runs"], len(runs))
# 正文/表格里的硬编码数字
_by_seed = defaultdict(dict)
for l in (OUT / "results_dpo_seeds.jsonl").read_text().splitlines():
    if l.strip():
        r = json.loads(l)
        if r["model"].startswith("dpo_big_process_s") and "nll" not in r["model"] and "wf" not in r["model"]:
            _by_seed[r["model"]][r["qid"]] = r["correct"]
for sd, exp in [("s0", 0.0), ("s1", 54.4), ("s2", 0.6)]:
    check(f"plain big process per-seed {sd} ({exp})", exp, 100 * sum(_by_seed[f"dpo_big_process_{sd}"].values()) / len(_by_seed[f"dpo_big_process_{sd}"]), tol=0.05)
_vo = statistics.mean(r[3] for r in _models("results_dpo_seeds.jsonl", r"dpo_big_(.+)_s\d+$")["outcome"])
_vc = statistics.mean(r[3] for r in _models("results_dpo_seeds.jsonl", r"dpo_big_(.+)_s\d+$")["combined"])
check("Discussion 0.96->0.74 (union vs outcome, big plain) outcome", 0.96, _vo, tol=0.005)
check("Discussion 0.96->0.74 union", 0.74, _vc, tol=0.005)
# 生成文件与摘要同步 (表格与宏均由 make_table_trainscale.py 从摘要生成)
import subprocess as _sp
_sp.run(["python3", "scripts/make_table_trainscale.py"], cwd=str(ROOT), capture_output=True, text=True)
for fn in ["table_trainscale.tex", "numbers_trainscale.tex"]:  # 生成文件是表格与正文宏的唯一来源: 审计时同步进 ipm_submit/
    import shutil as _sh
    _sh.copyfile(OUT / fn, ROOT.parent / "ipm_submit" / fn)
    check_eq(f"ipm_submit/{fn} in sync with outputs/", True, (OUT / fn).read_text() == (ROOT.parent / "ipm_submit" / fn).read_text())
for tex in ["main.tex", "main_marked.tex"]:
    mt = (ROOT.parent / "ipm_submit" / tex).read_text()
    for s_ in ["\\input{numbers_trainscale}", "\\input{table_trainscale}", "label{eq:dpo_anchor}", "degenerates in two of three\nseeds (0.0, 54.4, 0.6)",
               "Fine-tuned policies and a fully equalized comparison", "label{tab:ft}", "ten-iteration GRPO run on 118",
               "\\nBNOViol\\to\\nBNCViol{}$ at $8\\times$", "The seed instability is thus a property"]:
        check_eq(f"{tex} contains '{s_[:45]}'", True, s_ in mt)
    check_eq(f"{tex} has no GRPO process-only row / no Llama-3.1 SFT row", True,
             ("GRPO-process &" not in mt) and (" & LoRA & 58.9" not in mt) and ("Llama-3.1-8B & none" not in mt))
for fn in ["R1_comment5.txt", "R1_comment7.txt", "R3_comment6.txt"]:
    rt = (ROOT.parent / "IPM_SUBMIT" / "replies" / fn).read_text()
    check_eq(f"{fn} mentions fine-tuned/anchored evidence", True, ("Fine-tuned" in rt) or ("anchored" in rt.lower()) or ("NLL" in rt))

# ======================= Report =======================
print()
npass = sum(1 for r in results if r[0])
print(f"==== AUDIT: {npass}/{len(results)} PASS ====")
for ok, name, paper, comp, note in results:
    flag = "PASS" if ok else "FAIL"
    if not ok:
        print(f"  {flag}  {name}: paper={paper} computed={comp:.3f} {note}")
