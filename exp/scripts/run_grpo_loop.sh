#!/bin/bash
# run_grpo_loop.sh — 在一张卡上逐个跑 GRPO run (每个 run 训完立刻评测), 可与同卡上的轻量任务共卡 (不等空卡, 只看显存够不够).
#   CUDA_DEVICE_ORDER=PCI_BUS_ID: 让 CUDA_VISIBLE_DEVICES=N 与 nvidia-smi 的编号一致 (本机默认按速度编号, 2↔4 会错位).
# 用法: bash scripts/run_grpo_loop.sh <gpu> ["<seed>:<variant> ..."]      日志建议 /tmp/grpo_loop_gpu<gpu>.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-5}
SPECS=${2:-"1:outcome 1:process 2:mixed 2:outcome 2:process"}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "$(date +%T) GRPO loop on GPU$GPU: $SPECS"
for spec in $SPECS; do
  need=$(nvidia-smi --query-gpu=memory.total,memory.used --id=$GPU --format=csv,noheader,nounits | awk '{print $1-$2}')
  # GRPO 训练峰值约 58 GB; 同卡有别的任务在跑时, 余量不够就等 (每 2 分钟看一次)
  while [ "$need" -lt 62000 ]; do
    echo "[grpo_loop] GPU$GPU free $need MB (< 62000) -> wait $(date +%T)"; sleep 120
    need=$(nvidia-smi --query-gpu=memory.total,memory.used --id=$GPU --format=csv,noheader,nounits | awk '{print $1-$2}')
  done
  RUNS="$spec" WAIT_CMD=false bash scripts/run_grpo_queue.sh "$GPU"
done
echo "=== GRPO LOOP GPU$GPU DONE $(date +%T) ==="
