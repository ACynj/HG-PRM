#!/bin/bash
# run_dpo_big_rpo_queue2.sh — 带 chosen-NLL 锚定项 (DPO 损失 + α·NLL) 的大规模 DPO, 可多卡并行版:
#   与 run_dpo_big_rpo_queue.sh 完全相同的配置, 区别只有 (a) 锁按卡分开 (dpo_nll_queue_gpu<N>), 各卡跑互不重叠的 seed;
#   (b) CUDA_DEVICE_ORDER=PCI_BUS_ID — 本机 CUDA 默认按速度编号 (CUDA 2 = nvidia-smi 的 4 号卡), 必须强制按 PCI 序号,
#       否则 CUDA_VISIBLE_DEVICES=N 会落到别的卡上 (实测: "GPU2" 的 GRPO 实际跑在物理 4 号卡上).
# 用法: bash scripts/run_dpo_big_rpo_queue2.sh <gpu> "<seeds>" [alpha=1.0]     日志建议 /tmp/dpo_nll_queue_gpu<gpu>.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=${1:-4}
SEEDS=${2:-0}
ALPHA=${3:-1.0}
TAG="nll$(python3 -c "print(f'{$ALPHA:g}')")"
mkdir -p outputs/locks
LK=outputs/locks/dpo_nll_queue_gpu$GPU
mkdir "$LK" 2>/dev/null || { echo "[dpo_rpo_queue2] already running on GPU$GPU (pid $(cat $LK/pid 2>/dev/null))"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
BASE="big_combined_s0 big_outcome_s0 big_process_s0 big_combined_s1 big_outcome_s1 big_process_s1 big_combined_s2 big_outcome_s2 big_process_s2"
while :; do
  miss=0; for nm in $BASE; do [ -f outputs/ckpt_dpo_$nm/adapter_model.safetensors ] || miss=1; done
  [ $miss = 0 ] && break
  sleep 60
done
wait_free() {
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    total=$(nvidia-smi --query-gpu=memory.total --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    [ $((total - used)) -ge $1 ] && break; echo "[dpo_nll_queue2] waiting for $1 MB free on GPU$GPU (free $((total - used))) $(date +%T)"; sleep 120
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
    flock /tmp/dpo_eval.lock env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU python3 scripts/eval_dpo_seeds.py $nm > /tmp/dpo_big_eval_${v}_s${seed}_$TAG.log 2>&1
    grep "Acc" /tmp/dpo_big_eval_${v}_s${seed}_$TAG.log | tail -1 | sed "s/^/  $nm: /"
  done
done
echo "=== DPO RPO QUEUE2 (GPU$GPU seeds $SEEDS) DONE $(date +%T) ==="
