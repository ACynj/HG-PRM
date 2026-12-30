#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/eval_dpo_seeds.py — 多 seed DPO checkpoint 评测 (mean±std 用)
用法: python3 eval_grpo.py mixed_s0 [outcome_s1 ...]
参数为 <variant>_<seed>, checkpoint 位于 outputs/ckpt_grpo_<variant>_<seed>; 结果写入 results_grpo_seeds.jsonl。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_dpo import evaluate  # noqa: E402
from env.kg_env import load_all  # noqa: E402

MODEL = "/mnt/ssd/ynj/pro3/models/qwen2.5-7b"
OUT = ROOT / "outputs"


def main():
    names = sys.argv[1:]
    if not names:
        names = ["combined_s1", "combined_s2", "combined_s3"]

    data = json.loads((ROOT / "data" / "questions.json").read_text())
    questions = data["questions"]
    ents, cats, adj = load_all()
    ents_rev = {v: k for k, v in ents.items()}

    tok = AutoTokenizer.from_pretrained(MODEL)
    all_rows = []
    for nm in names:
        ckpt = OUT / f"ckpt_grpo_{nm}"
        if not (ckpt / "adapter_model.safetensors").exists():
            print(f"[skip] {nm}: no adapter weights")
            continue
        print(f"\n===== grpo_{nm} =====", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, device_map=None).to("cuda")
        model = PeftModel.from_pretrained(model, str(ckpt))
        model.eval()
        rows = evaluate(f"grpo_{nm}", model, tok, questions, ents,
                        cats, adj, ents_rev)
        all_rows += rows
        n = len(rows)
        seen = [r for r in rows if r["split_comp"] == "seen"]
        held = [r for r in rows if r["split_comp"] == "heldout"]
        print(f"  Acc {100*sum(r['correct'] for r in rows)/n:.1f}%  "
              f"seen {100*sum(r['correct'] for r in seen)/len(seen):.1f}%  "
              f"held {100*sum(r['correct'] for r in held)/len(held):.1f}%  "
              f"viol {sum(r['type_violations'] for r in rows)/n:.2f}/q",
              flush=True)
        del model
        torch.cuda.empty_cache()

    resfile = OUT / "results_grpo_seeds.jsonl"
    prev = {}
    if resfile.exists():  # 合并已评测的 seed, 不覆盖
        for l in resfile.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                prev[(r["model"], r["qid"])] = r
    for r in all_rows:
        prev[(r["model"], r["qid"])] = r
    resfile.write_text("\n".join(
        json.dumps(r, ensure_ascii=False) for r in prev.values()))
    print(f"\n-> {len(prev)} total rows -> outputs/results_grpo_seeds.jsonl")


if __name__ == "__main__":
    main()
