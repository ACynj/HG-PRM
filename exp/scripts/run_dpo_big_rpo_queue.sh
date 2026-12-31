#!/bin/bash
# run_dpo_big_rpo_queue.sh — 审稿补救实验: 带 chosen-NLL 锚定项 (DPO 损失 + α·NLL, TRL loss_type=['sigmoid','sft']) 的大规模 DPO
#   背景: 原配方 (从基座起训, 无锚定) 的 process-only DPO 在 5,345 对规模下塌缩 (loss→0.003, chosen logprob→-6.8).
#   锚定项在 DPO 损失上加 chosen 的 NLL 项, 是对抗 "似然位移" 的标准做法; 其余配置与原配方完全相同.
#   先跑 process (关键问题), 再 union / outcome; 每个 run 评完写进 results_dpo_seeds.jsonl.
# 用法: bash scripts/run_dpo_big_rpo_queue.sh <gpu> [seeds="0"] [alpha=1.0]
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-4}
SEEDS=${2:-0}
ALPHA=${3:-1.0}
TAG="nll$(python3 -c "print(f'{$ALPHA:g}')")"
mkdir -p outputs/locks
LK=outputs/locks/dpo_nll_queue
mkdir "$LK" 2>/dev/null || { echo "[dpo_rpo_queue] already running (pid $(cat $LK/pid 2>/dev/null))"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
BASE="big_combined_s0 big_outcome_s0 big_process_s0 big_combined_s1 big_outcome_s1 big_process_s1 big_combined_s2 big_outcome_s2 big_process_s2"
# 等主队列的 9 个 run 全部训完 (不与它们抢卡); 评测 (只需 ~16 GB) 可以与本队列并行
while :; do
  miss=0; for nm in $BASE; do [ -f outputs/ckpt_dpo_$nm/adapter_model.safetensors ] || miss=1; done
  [ $miss = 0 ] && break
  sleep 60
done
wait_free() {
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    total=$(nvidia-smi --query-gpu=memory.total --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    [ $((total - used)) -ge $1 ] && break; echo "[dpo_nll_queue] waiting for $1 MB free on GPU$GPU (free $((total - used))) $(date +%T)"; sleep 120
  done
}
for seed in $SEEDS; do
  for v in process combined outcome; do
    nm=big_${v}_s${seed}_$TAG
    [ -f outputs/ckpt_dpo_$nm/adapter_model.safetensors ] && { echo "[skip] $nm"; continue; }
    wait_free 45000
    echo "=== [train] $nm $(date +%T) ==="
    DPO_NLL_ALPHA=$ALPHA python3 scripts/dpo_seed_run_big.py $seed $GPU $v > /tmp/dpo_big_${v}_s${seed}_$TAG.log 2>&1 \
      || { echo "[FAILED] $nm"; tail -20 /tmp/dpo_big_${v}_s${seed}_$TAG.log; continue; }
    flock /tmp/dpo_eval.lock env CUDA_VISIBLE_DEVICES=$GPU python3 scripts/eval_dpo_seeds.py $nm > /tmp/dpo_big_eval_${v}_s${seed}_$TAG.log 2>&1
    grep "Acc" /tmp/dpo_big_eval_${v}_s${seed}_$TAG.log | tail -1 | sed "s/^/  $nm: /"
  done
done
echo "=== DPO RPO QUEUE DONE $(date +%T) ==="
