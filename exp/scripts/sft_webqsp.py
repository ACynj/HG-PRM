#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/sft_webqsp.py — 公平微调对比: 在 WebQSP 训练集的步进式黄金路径上微调策略
  默认 (LoRA): 与 scripts/train_dpo.py 的 sft_run 完全相同 (LoRA r=32, 3 epochs, lr 1e-4, batch 4×4, 同一 system prompt)
  --full     : 全参数微调 (与 RoG 相同的训练制度: 全部参数, 3 epochs, lr 2e-5, batch 4×4=16), 8-bit AdamW 省显存
               (无 bitsandbytes 时退回 adafactor)
  --base     : 基座模型路径 (默认 Qwen2.5-7B-Instruct; 例如 Llama-3.1-8B-Instruct 快照)
数据: outputs/sft_webqsp.json (build_webqsp_sft.py).  checkpoint: outputs/ckpt_<name>  (默认 name=sft_webqsp)
用法: python3 scripts/sft_webqsp.py <gpu> [--name sft_webqsp_full] [--full] [--base /path/to/model]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("gpu")
ap.add_argument("--name", default="sft_webqsp")
ap.add_argument("--full", action="store_true")
ap.add_argument("--base", default="")
ap.add_argument("--epochs", type=float, default=3.0)
ap.add_argument("--rows", default="sft_webqsp.json")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from train_dpo import MODEL, SYSTEM  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BASE = args.base or MODEL
CKPT = OUT / f"ckpt_{args.name}"
rows = json.loads((OUT / args.rows).read_text())
print(f"[{args.name}] rows={len(rows)} base={BASE} full={args.full} gpu={args.gpu}", flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map=None).to("cuda")
model.config.use_cache = False

from datasets import Dataset  # noqa: E402

ds = Dataset.from_list([
    {"messages": [{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": r["prompt"]},
                  {"role": "assistant", "content": r["response"]}]}
    for r in rows])
peft_config = None
extra = {}
if args.full:
    try:
        import bitsandbytes  # noqa: F401
        extra["optim"] = "adamw_bnb_8bit"
    except Exception:  # noqa: BLE001
        extra["optim"] = "adafactor"
    lr = 2e-5
else:
    from peft import LoraConfig
    peft_config = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                             task_type="CAUSAL_LM")
    lr = 1e-4
cfg = SFTConfig(
    output_dir=str(CKPT), per_device_train_batch_size=4,
    gradient_accumulation_steps=4, num_train_epochs=args.epochs, learning_rate=lr,
    lr_scheduler_type="cosine", warmup_steps=10, bf16=True,
    logging_steps=20, save_strategy="no", report_to=[], max_length=2048,
    seed=5, gradient_checkpointing=True, **extra)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
trainer.train()
trainer.save_model(str(CKPT))
tok.save_pretrained(str(CKPT))
print(f"[done] {args.name} -> {CKPT}", flush=True)
