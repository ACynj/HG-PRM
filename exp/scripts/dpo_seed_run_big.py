#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/dpo_seed_run_big.py — 审稿 R1-5: 扩大训练集上的 DPO 单次运行
与 dpo_seed_run.py 完全相同的训练配置 (LoRA r=32, 3 epochs, lr 5e-5, β=0.1, 从基座开始),
只是偏好对来自 outputs/dpo_data_big.json; checkpoint 名 dpo_big_<variant>_s<seed>.
用法: python3 dpo_seed_run_big.py <seed> <gpu> <combined|outcome|process>
"""
import json
import os
import random
import sys

seed = int(sys.argv[1])
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
variant = sys.argv[3] if len(sys.argv) > 3 else "combined"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

from train_dpo import load_model, dpo_run  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
# 数据文件可用 DPO_BIG_DATA 覆盖 (缺省 dpo_data_big.json = 原配方). 变体名含 "wf" (processwf / combinedwf) 时读
# dpo_data_big_wf.json: process 对只用 良构 负例 (真实存在但 off-track 的边), 不含 "Name [Type]" 格式错误负例 (见 build_dpo_pairs_big_wf.py).
DATA = os.environ.get("DPO_BIG_DATA", "dpo_data_big_wf.json" if variant.endswith("wf") else "dpo_data_big.json")
base_variant = {"processwf": "process", "combinedwf": "combined", "outcomewf": "outcome"}.get(variant, variant)
data = json.load(open(os.path.join(here, "..", "outputs", DATA)))
pairs = (data["pairs_process"] + data["pairs_outcome"]
         if base_variant == "combined"
         else (data["pairs_process"] if base_variant == "process"
               else data["pairs_outcome"]))
# 可选: 每个变体按 run seed 确定性子采样到 CAP 对 (控制训练时长; 三变体同量)
CAP = int(os.environ.get("DPO_BIG_CAP", "0"))
if CAP and len(pairs) > CAP:
    rng = random.Random(1000 + seed)
    pairs = rng.sample(pairs, CAP)
print(f"[big] variant={variant} seed={seed} data={DATA} pairs={len(pairs)}", flush=True)

tok, model = load_model()
# 可选: 审稿补救实验 — chosen 上的 NLL 锚定项 (rpo_alpha), 对抗 process-only DPO 的似然位移塌缩
RPO = float(os.environ.get("DPO_NLL_ALPHA", os.environ.get("DPO_RPO_ALPHA", "0")))
name = f"dpo_big_{variant}_s{seed}" + (f"_nll{RPO:g}" if RPO else "")
dpo_run(name, pairs, tok, model, seed=seed, rpo_alpha=RPO or None)
print(f"[seed-run done] {name}")
