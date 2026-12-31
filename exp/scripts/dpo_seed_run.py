#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/dpo_seed_run.py — 显式全种子 DPO 单次运行
用法: python3 dpo_seed_run.py <seed> <gpu> <combined|outcome|process>
seed 同时控制 LoRA 初始化与数据顺序（train_dpo.dpo_run 的 seed 参数）。
"""
import json
import os
import random
import sys

seed = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
variant = sys.argv[3] if len(sys.argv) > 3 else "combined"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

from train_dpo import load_model, dpo_run  # noqa: E402

data = json.load(open(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..",
    "outputs", "dpo_data.json")))
pairs = (data["pairs_process"] + data["pairs_outcome"]
         if variant == "combined"
         else (data["pairs_process"] if variant == "process"
               else data["pairs_outcome"]))

tok, model = load_model()
# 可选锚定 (与 dpo_seed_run_big.py 相同): DPO_NLL_ALPHA>0 时在 DPO 损失上加 α·NLL(chosen), checkpoint 名加后缀 _nll<α>
RPO = float(os.environ.get("DPO_NLL_ALPHA", "0"))
name = f"dpo_{variant}_s{seed}" + (f"_nll{RPO:g}" if RPO else "")
dpo_run(name, pairs, tok, model, seed=seed, rpo_alpha=RPO or None)
print(f"[seed-run done] {name}")
