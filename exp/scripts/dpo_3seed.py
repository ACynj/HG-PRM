"""3-seed DPO: 训练 process+outcome DPO 三个种子并保存"""
import os, sys, json, subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
sys.path.insert(0, os.path.dirname(__file__))
data = json.load(open("outputs/dpo_data.json"))
combined = data["pairs_process"] + data["pairs_outcome"]
from train_dpo import load_model, dpo_run
for seed in [1, 2, 3]:
    print(f"\n{'='*40} Seed {seed} {'='*40}")
    tok, model = load_model()
    import torch
    torch.manual_seed(seed)
    import random
    random.seed(seed)
    dpo_run(f"dpo_combined_s{seed}", combined, tok, model)
    del model
    torch.cuda.empty_cache()
    print(f"Seed {seed} done")
print("ALL 3 SEEDS DONE")
