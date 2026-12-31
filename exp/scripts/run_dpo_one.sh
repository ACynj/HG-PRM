#!/bin/bash
# run_dpo_one.sh — 单个扩大集 DPO run (训完即评; 已有 ckpt / 已有结果则跳过对应阶段). 名称规则与 dpo_seed_run_big.py 一致:
#   dpo_big_<variant>_s<seed>[_nll<alpha>]   (alpha 来自环境变量 DPO_NLL_ALPHA, 缺省 0 = 不锚定)
# 用法: [DPO_NLL_ALPHA=1.0] [DPO_BS=2 DPO_ACC=8] bash scripts/run_dpo_one.sh <gpu> <seed> <variant>
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${1:-0}
SEED=${2:-0}
V=${3:-process}
RPO=${DPO_NLL_ALPHA:-0}
TAG=$([ "$RPO" != "0" ] && python3 -c "print(f'nll{$RPO:g}')" || echo "")
NM=big_${V}_s${SEED}${TAG:+_$TAG}
RES=outputs/results_dpo_seeds.jsonl
if [ ! -f outputs/ckpt_dpo_$NM/adapter_model.safetensors ]; then
  echo "=== [train] $NM on GPU$GPU $(date +%T) ==="
  python3 scripts/dpo_seed_run_big.py "$SEED" "$GPU" "$V" > /tmp/dpo_big_${V}_s${SEED}${TAG:+_$TAG}.log 2>&1 \
    || { echo "[FAILED] $NM"; tail -20 /tmp/dpo_big_${V}_s${SEED}${TAG:+_$TAG}.log; exit 1; }
fi
if ! grep -q "\"model\": \"dpo_$NM\"" "$RES" 2>/dev/null; then
  echo "=== [eval] $NM on GPU$GPU $(date +%T) ==="
  flock /tmp/dpo_eval.lock python3 scripts/eval_dpo_seeds.py "$NM" > /tmp/dpo_big_eval_${V}_s${SEED}${TAG:+_$TAG}.log 2>&1
  grep "Acc" /tmp/dpo_big_eval_${V}_s${SEED}${TAG:+_$TAG}.log | tail -1 | sed "s/^/  $NM: /"
fi
echo "=== DPO ONE $NM DONE $(date +%T) ==="
