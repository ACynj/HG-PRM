#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/grpo_run.py — 审稿 R1-5: on-policy GRPO (group-relative policy optimization) 的训练时验证

设定与论文 DPO 实验对齐: 同一基座 (Qwen2.5-7B-Instruct), 同一 LoRA 配置, 同一 seen 组合
训练题 (UMLS split_comp=seen), 同一步级贪心评测 (eval_dpo.evaluate)。
 rollout : 每题采样 G 条轨迹 (T=1.0), 每步动作为一段 JSON; 环境按 KGEnv 的动作语义推进
 reward  : outcome  = 答案正确 (终点实体 == 黄金答案)             —— 传统结果奖励
           process  = 各步可部署符号分 r_sym (C1/C2/C3) 的均值     —— 过程奖励 (无需答案)
           mixed    = outcome + process
 adv    : 组内相对 (同题 G 条轨迹) A_i = (r_i - mean) / (std + eps), 整条轨迹共享 (GRPO)
 loss   : token 级 clipped surrogate (每轮按 MINI 条轨迹一个 minibatch 更新, 默认 32; HGPRM_GRPO_MINI=0 为整批一次更新)
           + β·KL(π‖π_ref) (k3 估计),
           π_ref = 关闭 LoRA 的基座 (无需第二个模型)
用法:  python3 scripts/grpo_run.py <seed> <outcome|process|mixed> <iters> <gpu> [G] [train_json]
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

seed = int(sys.argv[1])
variant = sys.argv[2] if len(sys.argv) > 2 else "mixed"
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
os.environ.setdefault("CUDA_VISIBLE_DEVICES", sys.argv[4] if len(sys.argv) > 4 else "0")
G = int(sys.argv[5]) if len(sys.argv) > 5 else 8
TRAIN_JSON = sys.argv[6] if len(sys.argv) > 6 else "questions.json"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from dpo_data import rebuild_obs  # noqa: E402
from env.kg_env import load_all  # noqa: E402
from symbolic.checker import Schema  # noqa: E402
from agents.policies import symbolic_score  # noqa: E402
from eval_dpo import SYSTEM, parse_json_first  # noqa: E402

torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)

MODEL = "/mnt/ssd/ynj/pro3/models/qwen2.5-7b"
OUT = ROOT / "outputs"
BETA_KL = 0.04
LR = 1e-5
GEN_BATCH = 96
TRAIN_MICRO = 8
MAX_NEW = 48


# ---------------------------------------------------------------------------
# 数据 / 环境
# ---------------------------------------------------------------------------
def load_train():
    data = json.loads((ROOT / "data" / TRAIN_JSON).read_text())
    qs = [q for q in data["questions"] if q["split_comp"] == "seen"]
    lim = int(os.environ.get("HGPRM_GRPO_LIMIT", "0"))   # 冒烟测试用
    return data, qs[:lim] if lim else qs


def step_env(q, adj, ents_rev, cur, rec):
    """与 eval_dpo.rollout 相同的动作语义: 边存在才移动."""
    nid = ents_rev.get(rec.get("neighbor", ""), -1)
    rel = rec.get("relation", "")
    ok = any(rr == rel and t2 == nid for (rr, t2) in adj[cur])
    return (nid if ok else cur), ok, rel, nid


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------
@torch.no_grad()
def rollout(model, tok, qs, G, ents, cats, adj, ents_rev, schema):
    model.eval()
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    trajs = []
    for qi, q in enumerate(qs):
        for g in range(G):
            trajs.append({"qi": qi, "q": q, "cur": q["start_id"], "step": 0,
                          "done": False, "samples": [], "syms": []})
    while True:
        active = [t for t in trajs if not t["done"]]
        if not active:
            break
        for i in range(0, len(active), GEN_BATCH):
            chunk = active[i:i + GEN_BATCH]
            prompts = [tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": rebuild_obs(
                     t["q"], ents, cats, adj, t["cur"], t["step"], ents_rev)}],
                tokenize=False, add_generation_prompt=True) for t in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                      max_length=1792).to("cuda")
            out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                 max_new_tokens=MAX_NEW, pad_token_id=pad)
            gen = out[:, enc.input_ids.shape[1]:]
            for t, ids, pin in zip(chunk, gen, enc.input_ids):
                act_ids = [int(x) for x in ids if x not in (pad, tok.eos_token_id)]  # noqa: E501
                text = tok.decode(act_ids, skip_special_tokens=True)
                rec = parse_json_first(text)
                cur_before = t["cur"]
                sym = symbolic_score(t["q"], schema, ents, cats, adj, cur_before,
                                     rec.get("relation", ""), rec.get("neighbor", ""),
                                     ents_rev, t["step"])
                cur_after, ok, _, _ = step_env(t["q"], adj, ents_rev, cur_before, rec)
                # 左 padding → 去掉 pad 得到真实 prompt ids
                plen = sum(1 for x in pin.tolist() if x != pad)
                t["samples"].append({"prompt_ids": pin[-plen:].tolist(),
                                     "action_ids": act_ids, "text": text})
                t["syms"].append(sym)
                t["cur"] = cur_after
                t["step"] += 1
                if t["step"] >= t["q"]["hop"]:
                    t["done"] = True
                    finals = set(t["q"].get("answer_ids", [t["q"].get("answer_id")]))
                    t["correct"] = t["cur"] in finals
    return trajs


def traj_reward(t, variant):
    proc = float(np.mean(t["syms"])) if t["syms"] else 0.0
    out = 1.0 if t["correct"] else 0.0
    if variant == "outcome":
        return out
    if variant == "process":
        return proc
    return out + proc


# ---------------------------------------------------------------------------
# 训练: token 级 clipped surrogate + KL(π‖π_ref)
# ---------------------------------------------------------------------------
def seq_logprobs(model, batch, device):
    """batch: list of (prompt_ids, action_ids). 返回每条序列 action token 的 logprob 列表与 KL 项."""
    maxlen = max(len(p) + len(a) for p, a in batch)
    ids = torch.full((len(batch), maxlen), 0, dtype=torch.long)
    att = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, (p, a) in enumerate(batch):
        seq = p + a
        ids[i, :len(seq)] = torch.tensor(seq)
        att[i, :len(seq)] = 1
    ids = ids.to(device); att = att.to(device)
    logits = model(input_ids=ids, attention_mask=att).logits  # [B, L, V]
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tgt = ids[:, 1:]
    tokp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)      # [B, L-1]
    out_lp, out_kl = [], []
    for i, (p, a) in enumerate(batch):
        s, e = len(p) - 1, len(p) - 1 + len(a)
        out_lp.append(tokp[i, s:e])
    return out_lp


def k3(lp_pol, lp_ref):
    d = lp_ref - lp_pol
    return (d.exp() - d - 1.0)


MINI = int(os.environ.get("HGPRM_GRPO_MINI", "32"))      # 每个 optimizer step 的轨迹数; 0 = 整批一次更新
EPOCHS = int(os.environ.get("HGPRM_GRPO_EPOCHS", "1"))   # 每轮 rollout 数据重复使用的 epoch 数


def update(model, samples, optimizer):
    """samples: list of dict(prompt_ids, action_ids, adv).
    MINI > 0 (标准 GRPO 的 minibatch 更新): 先 no_grad 算好 π_ref 与更新前策略 π_old 的 token logprob,
      然后每 MINI 条轨迹做一次 clipped-surrogate 更新, ratio = π_θ / π_old (同一轮内后续 minibatch 已是轻微 off-policy, 由 clip 兜住).
    MINI = 0: 整批梯度累积后只更新一次 (ratio ≡ 1)."""
    model.train()
    samples = [s for s in samples if len(s["action_ids"]) > 0]
    chunks = [samples[i:i + TRAIN_MICRO] for i in range(0, len(samples), TRAIN_MICRO)]
    with torch.no_grad():
        with model.disable_adapter():
            for ch in chunks:
                for s, l in zip(ch, seq_logprobs(model, [(s["prompt_ids"], s["action_ids"]) for s in ch], "cuda")):
                    s["ref_lp"] = l
        if MINI > 0:
            for ch in chunks:
                for s, l in zip(ch, seq_logprobs(model, [(s["prompt_ids"], s["action_ids"]) for s in ch], "cuda")):
                    s["old_lp"] = l

    def loss_on(mb, ntok):
        pol_lp = seq_logprobs(model, [(s["prompt_ids"], s["action_ids"]) for s in mb], "cuda")
        loss, pg_s, kl_s = None, 0.0, 0.0
        for s, lp in zip(mb, pol_lp):
            kl = k3(lp, s["ref_lp"].to(lp.device))
            term = BETA_KL * kl.sum() / ntok
            if abs(s["adv"]) > 1e-8:
                ratio = (lp - s["old_lp"].to(lp.device)).exp() if "old_lp" in s else torch.ones_like(lp)
                un = ratio * s["adv"]
                cl = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * s["adv"]
                term = term - torch.min(un, cl).sum() / ntok
                pg_s += float((-s["adv"] * lp.detach()).sum()) / ntok
            kl_s += float(kl.detach().sum()) / ntok
            loss = term if loss is None else loss + term
        return loss, pg_s, kl_s

    stats = {"pg": 0.0, "kl": 0.0, "steps": 0}
    w_tot = 0.0
    params = [p for p in model.parameters() if p.requires_grad]
    for _ep in range(EPOCHS if MINI > 0 else 1):
        order = list(range(len(samples)))
        if MINI > 0:
            random.shuffle(order)
        for i in range(0, len(order), MINI if MINI > 0 else len(order)):
            mb = [samples[j] for j in order[i:i + (MINI if MINI > 0 else len(order))]]
            ntok = sum(len(s["action_ids"]) for s in mb)
            optimizer.zero_grad(set_to_none=True)
            for k in range(0, len(mb), TRAIN_MICRO):
                loss, pg_s, kl_s = loss_on(mb[k:k + TRAIN_MICRO], ntok)
                if loss is not None:
                    loss.backward()
                stats["pg"] += pg_s * ntok
                stats["kl"] += kl_s * ntok
            w_tot += ntok
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            stats["steps"] += 1
    stats["pg"] /= max(w_tot, 1.0)
    stats["kl"] /= max(w_tot, 1.0)
    return stats


def main():
    data, qs = load_train()
    ents, cats, adj = load_all()
    ents_rev = {v: k for k, v in ents.items()}
    schema = Schema(triples={tuple(t) for t in data["schema"]})
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LR, weight_decay=0.0)
    name = f"grpo_{variant}_s{seed}"
    log = []
    for it in range(ITERS):
        t0 = time.time()
        trajs = rollout(model, tok, qs, G, ents, cats, adj, ents_rev, schema)
        rewards = {}
        samples = []
        for t in trajs:
            r = traj_reward(t, variant)
            rewards.setdefault(t["qi"], []).append(r)
            t["r"] = r
        for t in trajs:
            grp = rewards[t["qi"]]
            mean, std = float(np.mean(grp)), float(np.std(grp))
            adv = (t["r"] - mean) / (std + 1e-4) if std > 1e-6 else 0.0
            for s, sym in zip(t["samples"], t["syms"]):
                samples.append({"prompt_ids": s["prompt_ids"], "action_ids": s["action_ids"],
                                "adv": adv, "sym": sym})
        # on-policy: 整批只做一次更新 (梯度累积期间策略不变 → ratio ≡ 1), 无需单独记录旧 logprob
        stats = update(model, samples, optimizer)
        acc = 100 * np.mean([t["correct"] for t in trajs])
        msym = float(np.mean([np.mean(t["syms"]) for t in trajs]))
        rec = {"iter": it, "sampled_acc": round(acc, 1), "mean_sym": round(msym, 3),
               "mean_r": round(float(np.mean([t["r"] for t in trajs])), 3),
               "frac_nonzero_adv": round(float(np.mean([abs(s["adv"]) > 1e-8 for s in samples])), 3),
               "pg": round(stats["pg"], 4), "kl": round(stats["kl"], 4), "steps": stats["steps"],
               "secs": round(time.time() - t0)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        (OUT / f"{name}_log.json").write_text(json.dumps(log, indent=1))
    model.save_pretrained(str(OUT / f"ckpt_{name}"))
    print(f"[grpo done] ckpt_{name}")


if __name__ == "__main__":
    main()
