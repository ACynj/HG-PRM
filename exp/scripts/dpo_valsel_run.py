#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/dpo_valsel_run.py — 带验证集 checkpoint 选择的 DPO 运行
协议: 从 seen 题中按固定 seed=999 留 15% 做验证(题级切分, 两变体/所有 seed 完全一致),
逐 epoch 保存, 按验证准确率(平局取更早 epoch=更少漂移)选最优 checkpoint。
用法: python3 dpo_valsel_run.py <seed> <gpu> <combined|outcome>
"""
import json
import os
import random
import re
import shutil
import sys

seed = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
variant = sys.argv[3] if len(sys.argv) > 3 else "combined"
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(_here))  # exp root: env/ 包

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from peft import PeftModel  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import DPOConfig, DPOTrainer  # noqa: E402
from peft import LoraConfig  # noqa: E402

from train_dpo import MODEL, SYSTEM, OUT  # noqa: E402
from env.kg_env import load_all  # noqa: E402
from eval_dpo import rollout  # noqa: E402

# ---- 数据与题级切分 -----------------------------------------------------
data = json.load(open(os.path.join(OUT, "dpo_data.json")))
questions = json.loads(open(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..",
    "data", "questions.json")).read())["questions"]

def fingerprint(prompt):
    m = re.match(r"Question: Start at entity '(.+?)'\. Follow these "
                 r"relations in order: (.+?)\. ", prompt)
    return (m.group(1), m.group(2)) if m else None

qmap = {(q["start"], " -> ".join(q["rel_seq"])): q for q in questions}
pairs = (data["pairs_process"] + data["pairs_outcome"]
         if variant == "combined" else data["pairs_outcome"])

# 固定验证切分: seen 题的 15% (seed=999, 与训练 seed 无关)
seen_qs = sorted([q for q in questions if q["split_comp"] == "seen"],
                 key=lambda q: q["qid"])
vrng = random.Random(999)
val_qids = {q["qid"] for q in vrng.sample(seen_qs, k=round(0.15 * len(seen_qs)))}
val_questions = [q for q in seen_qs if q["qid"] in val_qids]

train_pairs, val_fp = [], {(q["start"], " -> ".join(q["rel_seq"]))
                           for q in val_questions}
for p in pairs:
    fp = fingerprint(p["prompt"])
    if fp is None or fp not in val_fp:
        train_pairs.append(p)
print(f"[{variant} s{seed}] pairs: {len(pairs)} -> train {len(train_pairs)}, "
      f"val questions {len(val_questions)}", flush=True)

SMOKE = bool(os.environ.get("HGPRM_SMOKE"))
if SMOKE:
    train_pairs = train_pairs[:8]
    val_questions = val_questions[:4]
    print("[smoke] truncated pairs/val", flush=True)

# ---- 训练 (逐 epoch 保存) ------------------------------------------------
ds = Dataset.from_list([
    {"prompt": [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": p["prompt"]}],
     "chosen": [{"role": "assistant", "content": p["chosen"]}],
     "rejected": [{"role": "assistant", "content": p["rejected"]}]}
    for p in train_pairs])
lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")
run_name = f"dpo_{variant}_v{seed}"
if SMOKE:
    run_name += "_smoke"
ckpt_dir = OUT / f"tmp_{run_name}"
cfg = DPOConfig(
    output_dir=str(ckpt_dir), per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=1 if SMOKE else 3, learning_rate=5e-5,
    lr_scheduler_type="cosine", warmup_steps=10, bf16=True,
    logging_steps=20, save_strategy="epoch", save_only_model=True,
    report_to=[], max_length=2048, beta=0.1, seed=seed,
    gradient_checkpointing=True)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map=None).to("cuda")
model.config.use_cache = False
trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds,
                     processing_class=tok, peft_config=lora)
trainer.train()
del trainer
torch.cuda.empty_cache()

# ---- 验证选择 ------------------------------------------------------------
ents, cats, adj = load_all()
ents_rev = {v: k for k, v in ents.items()}
sub_dirs = sorted([d for d in ckpt_dir.iterdir()
                   if d.is_dir() and d.name.startswith("checkpoint")],
                  key=lambda d: int(d.name.split("-")[1]))
final_dir = OUT / f"ckpt_{run_name}"
best_acc, best_dir = -1.0, None
for d in sub_dirs:  # 早 -> 晚; 平局取更早
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map=None).to("cuda")
    m = PeftModel.from_pretrained(m, str(d))
    m.eval()
    state = rollout(m, tok, val_questions, ents, cats, adj, ents_rev,
                    batch=18)
    acc = sum(
        1 for s in state.values()
        if s["cur"] in set(s["q"].get("answer_ids",
                                      [s["q"].get("answer_id")]))
    ) / len(val_questions)
    print(f"  {d.name}: val acc {acc:.3f}", flush=True)
    if acc > best_acc:
        best_acc, best_dir = acc, d
    del m
    torch.cuda.empty_cache()
print(f"[select] {best_dir.name} (val acc {best_acc:.3f})", flush=True)
if final_dir.exists():
    shutil.rmtree(final_dir)
shutil.copytree(best_dir, final_dir)
shutil.rmtree(ckpt_dir)
print(f"[valsel done] {run_name} <- {best_dir.name}", flush=True)
