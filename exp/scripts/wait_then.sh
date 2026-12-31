#!/bin/bash
# wait_then.sh — 等某个条件成立 (每 60 s 检查一次, 最长 8 h) 后执行给定命令. 用于把后续 run 串到同卡的前一个 run 后面.
# 用法: bash scripts/wait_then.sh '<条件命令, 退出码 0 = 成立>' <命令...>
#   例: bash scripts/wait_then.sh "grep -q '\"model\": \"dpo_big_processwf_s0\"' outputs/results_dpo_seeds.jsonl" bash scripts/run_dpo_wf.sh 0 0 combinedwf
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
COND=$1; shift
t0=$(date +%s)
until eval "$COND" >/dev/null 2>&1; do
  [ $(( $(date +%s) - t0 )) -gt 28800 ] && { echo "[wait_then] timeout waiting for: $COND"; exit 1; }
  sleep 60
done
echo "$(date +%T) condition met: $COND -> $*"
exec "$@"
