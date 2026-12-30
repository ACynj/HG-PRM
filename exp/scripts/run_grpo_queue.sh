#!/bin/bash
# run_grpo_queue.sh — 审稿 R1-5: GRPO 队列 (等待当前运行结束后依次执行), 最后统一评测
set -u
cd /mnt/ssd/ynj/pro3/exp
GPU=${1:-0}
ITERS=${ITERS:-10}
# 等待已在运行的 grpo_run 结束 (避免显存超额)
while pgrep -f "python3 scripts/grpo_run.py" >/dev/null; do sleep 60; done
for spec in "0 outcome" "0 process" "1 mixed"; do
  set -- $spec; seed=$1; v=$2
  if [ -f outputs/ckpt_grpo_${v}_s${seed}/adapter_model.safetensors ]; then echo "[skip] grpo_${v}_s${seed}"; continue; fi
  echo "=== [grpo] ${v}_s${seed} $(date +%H:%M) ==="
  CUDA_VISIBLE_DEVICES=$GPU python3 scripts/grpo_run.py $seed $v $ITERS $GPU 8 > /tmp/grpo_${v}_s${seed}.log 2>&1 || echo "[FAILED] grpo_${v}_s${seed}"
done
echo "=== [eval] $(date +%H:%M) ==="
CUDA_VISIBLE_DEVICES=$GPU python3 scripts/eval_grpo.py mixed_s0 outcome_s0 process_s0 mixed_s1 > /tmp/grpo_eval.log 2>&1
grep "Acc\|grpo_" /tmp/grpo_eval.log | tail -12
echo "=== GRPO QUEUE DONE $(date +%H:%M) ==="
