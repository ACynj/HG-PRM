#!/bin/bash
# run_r1_experiments.sh — 一审返修新实验矩阵 (Qwen 本地服务 :8000)
# 1) 金边丢弃鲁棒性: greedy+beam × dropout {0.25,0.5,0.75,1.0}
# 2) 严格合取消融: beam × 3 排序种子 (HGPRM_SYM_MODE=min)
set -u
cd /mnt/ssd/ynj/pro3/exp
export HGPRM_PROVIDER=local
export LOCAL_LLM_BASE_URL=http://localhost:8000/v1
export LOCAL_LLM_API_KEY=local
export HGPRM_MODEL=Qwen/Qwen2.5-7B-Instruct
unset HGPRM_SYM_MODE

echo "=== [1/2] gold-edge dropout ==="
for p in 0.25 0.5 0.75 1.0; do
  tag="goldrop_${p}"
  echo "--- dropout=$p -> results_${tag}.jsonl"
  HGPRM_GOLD_DROPOUT=$p HGPRM_ORDER_SEED=0 \
    python3 scripts/run_experiment.py --methods greedy,beam \
    --threads 8 --tag "$tag" 2>&1 | tail -2
done
unset HGPRM_GOLD_DROPOUT

echo "=== [2/2] strict-conjunction ablation ==="
for ord in 0 1 2; do
  tag="conj_ord${ord}"
  echo "--- sym=min ord=$ord -> results_${tag}.jsonl"
  HGPRM_SYM_MODE=min HGPRM_ORDER_SEED=$ord \
    python3 scripts/run_experiment.py --methods beam \
    --threads 8 --tag "$tag" 2>&1 | tail -2
done
echo "=== ALL R1 EXPERIMENTS DONE ==="
