#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/diag_collapse.py — 诊断 process-only DPO 塌缩: 塌缩的 checkpoint 到底在输出什么?
与 eval_dpo.rollout 完全相同的 prompt / 解码 (greedy, max_new_tokens=48), 抽 N 题 (seen/held 各半), 打印:
  * 第 1 步与第 2 步的原始输出文本 (去重计数) + 解析后的动作 + 是否为真实边
  * 首个生成 token 的分布熵, 以及 "规范化正确动作" 在该状态下的序列 logprob (与训练日志的 logps/chosen 口径一致)
用法: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> python3 scripts/diag_collapse.py big_process_s0 [big_process_s1 ...] [N=24]
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dpo_data import rebuild_obs  # noqa: E402
from eval_dpo import SYSTEM, parse_json_first  # noqa: E402
from env.kg_env import load_all  # noqa: E402

MODEL = "/mnt/ssd/ynj/pro3/models/qwen2.5-7b"
OUT = ROOT / "outputs"


@torch.no_grad()
def gen(model, tok, obs_list, batch=16):
    """与 eval_dpo.rollout 完全一致: system+user 走 chat template, greedy, max_new_tokens=48."""
    pad = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": obs}],
        tokenize=False, add_generation_prompt=True) for obs in obs_list]
    outs, ents1 = [], []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=1792).to("cuda")
        out = model.generate(**enc, max_new_tokens=48, do_sample=False,
                             pad_token_id=tok.pad_token_id, output_scores=True,
                             return_dict_in_generate=True)
        # 首个生成 token 的分布熵 (新版 transformers 的 scores 是 tuple(tuple(tensor)): 每步再按 batch 拆)
        s0 = out.scores[0]
        if isinstance(s0, (tuple, list)):
            s0 = torch.stack(list(s0))
        p = torch.softmax(s0.float(), -1)
        ents1 += (-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).tolist()
        outs += tok.batch_decode(out.sequences[:, enc.input_ids.shape[1]:],
                                 skip_special_tokens=True)
    return outs, ents1


@torch.no_grad()
def seq_logp(model, tok, prompt, response):
    """response 在 prompt 条件下的序列 logprob (只对 response 的 token 计)."""
    msg = tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": prompt}],
                                  tokenize=False, add_generation_prompt=True)
    a = tok(msg, return_tensors="pt").input_ids.to("cuda")
    b = tok(response, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    ids = torch.cat([a, b], 1)
    lp = torch.log_softmax(model(ids).logits.float(), -1)
    tot = 0.0
    for j in range(b.shape[1]):
        tot += lp[0, a.shape[1] - 1 + j, b[0, j]].item()
    return tot


def main():
    args = [a for a in sys.argv[1:]]
    names = [a for a in args if not a.isdigit()]
    N = next((int(a) for a in args if a.isdigit()), 24)
    data = json.loads((ROOT / "data" / "questions.json").read_text())
    questions = data["questions"]
    ents, cats, adj = load_all()
    ents_rev = {v: k for k, v in ents.items()}
    seen = [q for q in questions if q["split_comp"] == "seen"][: N // 2]
    held = [q for q in questions if q["split_comp"] == "heldout"][: N // 2]
    sub = seen + held
    tok = AutoTokenizer.from_pretrained(MODEL)
    report = {}
    for nm in names:
        ckpt = OUT / f"ckpt_dpo_{nm}"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map=None).to("cuda")
        if nm != "base":
            model = PeftModel.from_pretrained(model, str(ckpt))
        model.eval()
        # ---- 第 1 步: 每题在起始节点上生成 ----
        prompts = [rebuild_obs(q, ents, cats, adj, q["start_id"], 0, ents_rev) for q in sub]
        texts, ents1 = gen(model, tok, prompts)
        acts, edge_ok, parse_ok = [], 0, 0
        for q, t in zip(sub, texts):
            a = parse_json_first(t)
            if a.get("relation") or a.get("neighbor"):
                parse_ok += 1
            rel, nb = a.get("relation", ""), a.get("neighbor", "")
            nid = ents_rev.get(nb, -1)
            ok = any(rr == rel and t2 == nid for (rr, t2) in adj[q["start_id"]])
            edge_ok += ok
            acts.append({"relation": rel, "neighbor": nb})
        uniq = Counter(json.dumps(a, ensure_ascii=False) for a in acts)
        # ---- 规范化正确动作 (黄金第 1 步) 的 logprob ----
        lps = []
        for q in sub[:8]:
            hn, r, tn = q["gt_path"][0]
            lps.append(seq_logp(model, tok, prompts[sub.index(q)],
                                json.dumps({"relation": r, "neighbor": tn})))
        # ---- 同一条 prompt 下 "带类型后缀" 的名字 (训练里最常见的 rejected 形式) 的 logprob ----
        lps_suf = []
        for q in sub[:8]:
            hn, r, tn = q["gt_path"][0]
            suf = f"{tn} [{cats[ents_rev[tn]]}]"
            lps_suf.append(seq_logp(model, tok, prompts[sub.index(q)],
                                    json.dumps({"relation": r, "neighbor": suf})))
        rep = {"n": len(sub), "parse_ok": parse_ok, "edge_ok": edge_ok,
               "n_unique_actions": len(uniq), "first_token_entropy_mean": sum(ents1) / len(ents1),
               "top_actions": uniq.most_common(4),
               "gold_action_logp_mean": sum(lps) / len(lps),
               "suffixed_name_logp_mean": sum(lps_suf) / len(lps_suf),
               "raw_first3": texts[:3]}
        report[nm] = rep
        print(f"\n===== {nm} =====")
        print(json.dumps({k: v for k, v in rep.items() if k != "raw_first3"}, ensure_ascii=False, indent=1))
        for t in texts[:3]:
            print("  RAW:", repr(t[:160]))
        del model
        torch.cuda.empty_cache()
    (OUT / "diag_collapse.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print("\n-> outputs/diag_collapse.json")


if __name__ == "__main__":
    main()
