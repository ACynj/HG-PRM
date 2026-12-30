#!/bin/bash
# run_prompt_sweep.sh — 审稿 R4-5: 提示词改写 / 问题改写 / 上下文歧义 扫描 (Qwen 本地服务 :8000)
# 变体: ins2 ins3 (指令改写) | q2 q3 (问题改写) | amb_notype (隐藏邻居类型) | amb_nohint (去掉答案类型提示)
set -u
cd /mnt/ssd/ynj/pro3/exp
export HGPRM_PROVIDER=local LOCAL_LLM_BASE_URL=http://localhost:8000/v1 LOCAL_LLM_API_KEY=local
export HGPRM_MODEL=Qwen/Qwen2.5-7B-Instruct HGPRM_ORDER_SEED=0
unset HGPRM_SYM_MODE HGPRM_GOLD_DROPOUT
for v in ins2 ins3 q2 q3 amb_notype amb_nohint; do
  HGPRM_PROMPT_VARIANT=$v python3 scripts/run_experiment.py --methods greedy,sc,tokbon,beam \
      --threads 6 --tag "prompt_$v" > /tmp/sweep_$v.log 2>&1 &
done
wait
echo "=== PROMPT SWEEP DONE ==="
