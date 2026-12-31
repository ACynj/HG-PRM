#!/bin/bash
# run_dpo_small_nll2.sh — (显存切分可用环境变量 DPO_BS/DPO_ACC 覆盖, 乘积须为 16) 641 对小集上的锚定 DPO (DPO + α·NLL(chosen), α=1), 与扩大集的锚定 run 同配方; 逐个训练并评测.
#   checkpoint / 结果名: dpo_<variant>_s<seed>_nll1 (与原配方 dpo_<variant>_s<seed> 并存, 便于同 seed 对照).
#   显存: DPO_BS=2 DPO_ACC=8 (有效 batch 16 不变), 约 34 GB, 可与同卡上已有的任务共卡.
# 用法: bash scripts/run_dpo_small_nll.sh <gpu> "<seed>:<variant> <seed>:<variant> ..."    日志建议 /tmp/dpo_small_nll_gpu<gpu>.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${1:-0}
RES=outputs/results_dpo_seeds.jsonl
for spec in ${2:-"4:process 5:process 6:process"}; do
  SEED=${spec%%:*}; V=${spec##*:}
  NM=${V}_s${SEED}_nll1
  if [ ! -f outputs/ckpt_dpo_$NM/adapter_model.safetensors ]; then
    echo "=== [train] $NM on GPU$GPU $(date +%T) ==="
    DPO_NLL_ALPHA=1.0 DPO_BS=${DPO_BS:-2} DPO_ACC=${DPO_ACC:-8} python3 scripts/dpo_seed_run.py "$SEED" "$GPU" "$V" > /tmp/dpo_small_$NM.log 2>&1 \
      || { echo "[FAILED] $NM"; tail -20 /tmp/dpo_small_$NM.log; continue; }
  fi
  if ! grep -q "\"model\": \"dpo_$NM\"" "$RES" 2>/dev/null; then
    echo "=== [eval] $NM on GPU$GPU $(date +%T) ==="
    flock /tmp/dpo_eval.lock python3 scripts/eval_dpo_seeds.py "$NM" > /tmp/dpo_small_eval_$NM.log 2>&1
    grep "Acc" /tmp/dpo_small_eval_$NM.log | tail -1 | sed "s/^/  $NM: /"
  fi
done
echo "=== DPO SMALL NLL GPU$GPU DONE $(date +%T) ==="
