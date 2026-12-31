#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/rog_official_eval.py — 审稿 R1-7 / R3-6: 用官方 RoG-7B 权重在同题上对比 + HG-PRM 互补实验

两阶段:
  plan   : 完全按 RoG 官方流程 (src/qa_prediction/gen_rule_path.py) 采样关系路径
           prompt = prompts/llama2.txt + INSTRUCTION; num_beams=3, num_return_sequences=3,
           max_new_tokens=100, beam search (确定性). 输出 outputs/rog_plan_test.jsonl
  ground : 完全按 RoG 官方落地 (build_graph + bfs_with_rule + direct_answer) 得到答案集合,
           再计算:
             (a) RoG 官方指标  Hit = 任一落地答案命中 (union, 子串匹配)
             (b) 严格单答案    top-1 (首个落地路径终点) / majority (最常见终点)
             (c) HG-PRM 互补   对每条落地路径做 C1 schema 校验 (方向敏感), 只在校验通过
                              的路径里选答案 (verified top-1 / verified union)
           同时对本文 HG-PRM / greedy 在同一批题上用两套指标重算, 保证可比。
用法:
  python3 scripts/rog_official_eval.py plan   [--model /path/to/RoG] [--limit 0]
  python3 scripts/rog_official_eval.py ground [--subset 168|all] [--oracle]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ROG = Path("/mnt/ssd/ynj/pro3/RoG_code/src")
OUT = ROOT / "outputs"

PATH_RE = r"<PATH>(.*)<\/PATH>"
INSTRUCTION = ("Please generate a valid relation path that can be helpful for "
               "answering the following question: ")


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def load_rog_test():
    import pandas as pd
    files = sorted(glob.glob(str(ROOT / "data" / "webqsp_src" / "data" / "test-*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rows = []
    for r in df.itertuples(index=False):
        rows.append({"id": r.id, "question": r.question, "answer": list(r.answer),
                     "q_entity": list(r.q_entity), "a_entity": list(r.a_entity),
                     "graph": [list(t) for t in r.graph]})
    return rows


def our_subset_ids():
    d = json.loads((ROOT / "data" / "questions_webqsp.json").read_text())
    return {q["qid"]: q for q in d["questions"]}


# --------------------------------------------------------------------------
# 阶段 1: 规划 (与 RoG 官方 generate_seq 一致)
# --------------------------------------------------------------------------
def parse_prediction(pred):
    results = []
    for p in pred:
        m = re.search(PATH_RE, p)
        if m is None:
            continue
        results.append([x.strip() for x in m.group(1).split("<SEP>") if x.strip()])
    return results


def stage_plan(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
                                                 device_map="cuda")
    model.eval()
    rows = load_rog_test()
    if args.subset == "168":
        ids = set(our_subset_ids())
        rows = [r for r in rows if r["id"] in ids]
    if args.limit:
        rows = rows[:args.limit]
    out_path = OUT / f"rog_plan_{args.subset}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()}
    with open(out_path, "a") as f:
        for i, r in enumerate(rows):
            if r["id"] in done:
                continue
            text = ("[INST] <<SYS>>\n<</SYS>>\n" + INSTRUCTION + r["question"] + " [/INST]")
            input_ids = tok.encode(text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                output = model.generate(input_ids=input_ids, num_beams=3,
                                        num_return_sequences=3, early_stopping=False,
                                        do_sample=False, return_dict_in_generate=True,
                                        output_scores=True, max_new_tokens=100)
            preds = [p.strip() for p in tok.batch_decode(
                output.sequences[:, input_ids.shape[1]:], skip_special_tokens=True)]
            norm = torch.softmax(output.sequences_scores, dim=0).tolist()
            f.write(json.dumps({"id": r["id"], "question": r["question"],
                                "raw": preds, "norm_scores": norm,
                                "prediction": parse_prediction(preds)}) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"  planned {i + 1}/{len(rows)}", flush=True)
    print("->", out_path)



class _RogUtils:
    """RoG 官方 src/utils/graph_utils.py 中 build_graph / bfs_with_rule / get_truth_paths 的
    逐字拷贝 (原文件顶部 import walker 依赖其私有包, 故不直接 import)."""

    @staticmethod
    def build_graph(graph):
        import networkx as nx
        G = nx.Graph()
        for triplet in graph:
            h, r, t = triplet
            G.add_edge(h, t, relation=r.strip())
        return G

    @staticmethod
    def bfs_with_rule(graph, start_node, target_rule, max_p=10):
        from collections import deque
        result_paths = []
        queue = deque([(start_node, [])])
        while queue:
            current_node, current_path = queue.popleft()
            if len(current_path) == len(target_rule):
                result_paths.append(current_path)
            if len(current_path) < len(target_rule):
                if current_node not in graph:
                    continue
                for neighbor in graph.neighbors(current_node):
                    rel = graph[current_node][neighbor]["relation"]
                    if rel != target_rule[len(current_path)] or len(current_path) > len(target_rule):
                        continue
                    queue.append((neighbor, current_path + [(current_node, rel, neighbor)]))
        return result_paths

    @staticmethod
    def get_truth_paths(q_entity, a_entity, graph):
        """RoG 官方: 所有最短路径 (q_entity → a_entity), 转为 (u, rel, v) 三元组序列."""
        import networkx as nx
        paths = []
        for h in q_entity:
            if h not in graph:
                continue
            for t in a_entity:
                if t not in graph:
                    continue
                try:
                    for p in nx.all_shortest_paths(graph, h, t):
                        paths.append(p)
                except Exception:  # noqa: BLE001  (官方代码: 裸 except)
                    pass
        result_paths = []
        for p in paths:
            result_paths.append([(p[i], graph[p[i]][p[i + 1]]["relation"], p[i + 1])
                                 for i in range(len(p) - 1)])
        return result_paths


def _rog_utils():
    return _RogUtils()

# --------------------------------------------------------------------------
# 阶段 2: 落地 + 评估
# --------------------------------------------------------------------------
def rog_norm(s):
    import string
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def rog_match(pred: str, gold: str) -> bool:
    return rog_norm(gold) in rog_norm(pred)


def exact_match(pred: str, gold: str) -> bool:
    return pred.strip() == gold.strip()


def evaluate(rows, plans, subset, schema, ntype, oracle=False):
    utils = _rog_utils()
    res = []
    for r in rows:
        qid = r["id"]
        gold = r["answer"]
        graph = utils.build_graph(r["graph"])
        plan = plans.get(qid)
        rules = plan["prediction"] if plan else []
        scores = plan["norm_scores"] if plan else []
        if oracle:
            # 官方 use_true 上界: 问题子图上连接 q_entity→a_entity 的真实关系路径
            paths = utils.get_truth_paths(r["q_entity"], r["a_entity"], graph)
            rules = sorted({tuple(p[1] for p in path) for path in paths})
            rules = [list(x) for x in rules]
            scores = [1.0] * len(rules)
        # 官方 direct_answer: 每个 (起始实体, 规则) 的全部落地路径, 取终点
        grounded = []   # (rule_idx, path, terminal)
        for ent in r["q_entity"]:
            for k, rule in enumerate(rules):
                for p in utils.bfs_with_rule(graph, ent, rule):
                    if len(p):
                        grounded.append((k, p, p[-1][-1]))
        terminals = [t for (_, _, t) in grounded]
        # ---- 等预算 recall@k: terminals 已按 (起始实体, 规则 beam 分数, BFS) 顺序; 去重后取前 k 个 ----
        #      我们的 4 步智能体 "宽松" = 4 个访问实体任一命中, 对应 RoG 的 recall@4
        uniq = list(dict.fromkeys(terminals))
        rec_at_k = {k: any(rog_match(" ".join(uniq[:k]), g) for g in gold) for k in (1, 2, 4, 8, 16)}
        # ---- RoG 官方指标 (union) ----
        union_rog = " ".join(terminals)
        # ---- 严格单答案 ----
        first = terminals[0] if terminals else ""
        majority = Counter(terminals).most_common(1)[0][0] if terminals else ""
        # ---- HG-PRM C1 校验 (方向敏感: (head_type, rel, tail_type) ∈ Σ) ----
        def conform(p):
            """C1 schema conformance, 方向无关: RoG 在无向子图上落地, 反向走边等价于走逆关系,
            故 (type(h), rel, type(t)) 或 (type(t), rel, type(h)) 任一在 Σ 内即合法."""
            for (h, rel, t) in p:
                th, tt = ntype.get(h, ""), ntype.get(t, "")
                if tt not in schema.get((th, rel), set()) and \
                   th not in schema.get((tt, rel), set()):
                    return False
            return True
        conf = [(k, p, t) for (k, p, t) in grounded if conform(p)]
        # 全测试集上多数题的实体不在本文的类型图里 (无法判定 ≠ 违反): 只在 "两端都有类型" 的步上统计 C1
        n_steps = n_typed = n_tc = n_ft = n_ftc = 0
        for (_, p, _) in grounded:
            all_typed = True
            for (h, rel, t) in p:
                n_steps += 1
                if h in ntype and t in ntype:
                    n_typed += 1
                    ok = ntype[t] in schema.get((ntype[h], rel), set()) or \
                        ntype[h] in schema.get((ntype[t], rel), set())
                    n_tc += ok
                else:
                    all_typed = False
            if all_typed:
                n_ft += 1; n_ftc += conform(p)
        # HG-PRM 校验 = C1 过滤 (只保留类型合法的落地路径); 聚合规则与 RoG 基线完全相同
        # (majority / union), 以便把"校验"的效果与"聚合方式"分离. 无路径通过则回退到全部.
        pool = conf if conf else grounded
        vt = Counter(t for (_, _, t) in pool).most_common(1)[0][0] if pool else ""
        v_union = " ".join(t for (_, _, t) in pool)
        rec = {"id": qid, "n_rules": len(rules), "n_grounded": len(grounded),
               "n_conform": len(conf), "terminals": terminals[:20],
               "n_terminals": len(uniq),
               **{f"rog_recall@{k}": v for k, v in rec_at_k.items()},
               "n_steps": n_steps, "n_steps_typed": n_typed, "n_steps_typed_conform": n_tc,
               "n_paths_fully_typed": n_ft, "n_paths_fully_typed_conform": n_ftc,
               "rog_union_rogmetric": any(rog_match(union_rog, g) for g in gold),
               "rog_first_rogmetric": bool(first) and any(rog_match(first, g) for g in gold),
               "rog_majority_rogmetric": bool(majority) and any(rog_match(majority, g) for g in gold),
               "hp_majority_rogmetric": bool(vt) and any(rog_match(vt, g) for g in gold),
               "hp_union_rogmetric": bool(v_union) and any(rog_match(v_union, g) for g in gold),
               "rog_first_exact": bool(first) and any(exact_match(first, g) for g in gold),
               "rog_majority_exact": bool(majority) and any(exact_match(majority, g) for g in gold),
               "hp_majority_exact": bool(vt) and any(exact_match(vt, g) for g in gold)}
        res.append(rec)
    keys = [k for k in res[0] if isinstance(res[0][k], bool)]
    summary = {k: round(100 * sum(r[k] for r in res) / len(res), 1) for k in keys}
    summary["n"] = len(res)
    summary["mean_rules"] = round(sum(r["n_rules"] for r in res) / len(res), 2)
    summary["mean_terminals"] = round(sum(r["n_terminals"] for r in res) / len(res), 1)
    summary["median_terminals"] = sorted(r["n_terminals"] for r in res)[len(res) // 2]
    summary["frac_any_grounded"] = round(100 * sum(1 for r in res if r["n_grounded"] > 0) / len(res), 1)
    summary["frac_any_conform"] = round(100 * sum(1 for r in res if r["n_conform"] > 0) / len(res), 1)
    summary["frac_steps_conform"] = round(
        100 * sum(r["n_conform"] for r in res) / max(1, sum(r["n_grounded"] for r in res)), 1)
    S = lambda k: sum(r[k] for r in res)  # noqa: E731
    summary["frac_steps_typed"] = round(100 * S("n_steps_typed") / max(1, S("n_steps")), 1)
    summary["typed_steps_conform"] = round(100 * S("n_steps_typed_conform") / max(1, S("n_steps_typed")), 1)
    summary["fully_typed_paths_conform"] = round(
        100 * S("n_paths_fully_typed_conform") / max(1, S("n_paths_fully_typed")), 1)
    summary["n_paths_fully_typed"] = S("n_paths_fully_typed")
    return summary, res


def our_results(ids):
    """本文 HG-PRM / greedy 在同一批题上的两种指标."""
    recs = [json.loads(l) for l in (OUT / "results_webqsp.jsonl").read_text().splitlines()]
    recs = [r for r in recs if "error" not in r and r["qid"] in ids]
    dd = {}
    for r in recs:
        dd[(r["method"], r["qid"])] = r
    qans = {q["qid"]: q["answers"] for q in json.loads(
        (ROOT / "data" / "questions_webqsp.json").read_text())["questions"]}
    out = {}
    for m in ["greedy", "beam"]:
        rs = [dd[(m, q)] for q in ids if (m, q) in dd]
        if not rs:
            continue
        final_exact = [any(exact_match(str(r.get("final", "")), g) for g in qans[r["qid"]]) for r in rs]
        out[m] = {
            "visit_based_hits1": round(100 * sum(r["correct"] for r in rs) / len(rs), 1),
            "final_exact_hits1": round(100 * sum(final_exact) / len(rs), 1),
            "rogmetric_hits1": round(100 * sum(
                any(rog_match(str(r.get("final", "")), g) for g in qans[r["qid"]]) for r in rs) / len(rs), 1),
            "viol_per_q": round(sum(r["type_violations"] for r in rs) / len(rs), 3),
            "calls_per_q": round(sum(r["n_llm_calls"] for r in rs) / len(rs), 2),
            "n": len(rs)}
    return out


def stage_ground(args):
    rows = load_rog_test()
    sub = our_subset_ids()
    if args.subset == "168":
        rows = [r for r in rows if r["id"] in sub]
    plans = {}
    pfile = OUT / f"rog_plan_{args.subset}.jsonl"
    if pfile.exists() and not args.oracle:
        plans = {json.loads(l)["id"]: json.loads(l) for l in pfile.read_text().splitlines() if l.strip()}
        rows = [r for r in rows if r["id"] in plans]
    g = json.loads((ROOT / "data" / "webqsp_graph.json").read_text())
    schema = defaultdict(set)
    for h, r_, t in g["triples"]:
        schema[(g["ntype"].get(h, ""), r_)].add(g["ntype"].get(t, ""))
    schema = dict(schema)
    tag = "oracle" if args.oracle else "plan"
    summary, res = evaluate(rows, plans, args.subset, schema, g["ntype"], oracle=args.oracle)
    summary["ours"] = our_results({r["id"] for r in rows})
    (OUT / f"rog_eval_{tag}_{args.subset}.json").write_text(
        json.dumps({"summary": summary, "per_question": res}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "ground"])
    ap.add_argument("--model", default="/mnt/ssd/ynj/pro3/models/RoG")
    ap.add_argument("--subset", default="168", choices=["168", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--oracle", action="store_true")
    args = ap.parse_args()
    if args.stage == "plan":
        stage_plan(args)
    else:
        stage_ground(args)
