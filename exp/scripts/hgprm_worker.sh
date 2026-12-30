#!/bin/bash
# hgprm_worker.sh — 在一张卡上顺序跑 HG-PRM 队列 (先 DPO 后 GRPO; 各队列内部按认领跳过已被别的卡做的 run)
# 用法: [WAIT_CMD='...'] bash scripts/hgprm_worker.sh <gpu> [both|dpo|grpo]
# 登记 /tmp/gpu_watch/worker_<gpu> (本 pid), 供看门狗 gpu_watch_hgprm.sh 判断该卡是否已有我们的 worker.
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-0}
MODE=${2:-both}
mkdir -p /tmp/gpu_watch/workers
echo $$ > /tmp/gpu_watch/workers/$GPU.$$
trap 'rm -f /tmp/gpu_watch/workers/'"$GPU"'.$$' EXIT
echo "$(date +%T) worker on GPU$GPU mode=$MODE pid=$$"
if [ "$MODE" = both ] || [ "$MODE" = dpo ]; then bash scripts/run_dpo_big_queue.sh "$GPU"; fi
# WAIT_CMD 未设置时不要传 "false" 进去, 让 run_grpo_queue.sh 用它自己的缺省 (本卡无进程才开始)
if [ "$MODE" = both ] || [ "$MODE" = grpo ]; then
  if [ -n "${WAIT_CMD:-}" ]; then export WAIT_CMD; else unset WAIT_CMD; fi
  bash scripts/run_grpo_queue.sh "$GPU"
fi
echo "$(date +%T) worker on GPU$GPU finished"
