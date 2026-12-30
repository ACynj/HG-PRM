#!/bin/bash
# run_dpo_big_queue.sh — 审稿 R1-5: 扩大训练集 DPO 队列 (3 变体 × 3 seeds), 之后统一评测
# 用法: DPO_BIG_CAP=4000 bash scripts/run_dpo_big_queue.sh <gpu>
set -u
cd /mnt/ssd/ynj/pro3/exp
GPU=${1:-0}
SEEDS=${SEEDS:-"0 1 2"}
VARIANTS=${VARIANTS:-"combined outcome process"}
for seed in $SEEDS; do
  for v in $VARIANTS; do
    if [ -f outputs/ckpt_dpo_big_${v}_s${seed}/adapter_model.safetensors ]; then
      echo "[skip] big_${v}_s${seed} exists"; continue
    fi
    echo "=== [train] big_${v}_s${seed} $(date +%H:%M) ==="
    python3 scripts/dpo_seed_run_big.py $seed $GPU $v > /tmp/dpo_big_${v}_s${seed}.log 2>&1 \
      || echo "[FAILED] big_${v}_s${seed}"
  done
done
NAMES=""
for seed in $SEEDS; do for v in $VARIANTS; do NAMES="$NAMES big_${v}_s${seed}"; done; done
echo "=== [eval] $NAMES $(date +%H:%M) ==="
python3 scripts/eval_dpo_seeds.py $NAMES > /tmp/dpo_big_eval.log 2>&1
tail -25 /tmp/dpo_big_eval.log
echo "=== DPO BIG DONE $(date +%H:%M) ==="
