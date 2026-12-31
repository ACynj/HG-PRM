#!/bin/bash
# run_webqsp_fair_queue.sh — 与 RoG "完全公平" 的对比 (所有外部条件拉平, 只剩方法差异):
#   同基座 (Llama-2-7b-chat) · 同训练制度 (全参数, 3 epochs, lr 2e-5, batch 16) · 同训练题 (RoG 训练集全部可达题, 含 1 跳)
#   · 同图访问 (HGPRM_SUBGRAPH=1: 智能体只能走本题子图内的边, RoG 也只在本题子图内落地) · 同评价口径 (宽松/严格, recall@4 另算)
#   步骤: 等 mask 队列结束 → SFT (全参) → 评测 零样本 Llama-2 与 SFT 策略 (greedy / HG-PRM / masked) → 汇总
# 用法: bash scripts/run_webqsp_fair_queue.sh <gpu>    日志 /tmp/webqsp_fair_queue.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-1}
L2=/mnt/ssd/ynj/pro3/models/Llama-2-7b-chat-hf
mkdir -p outputs/locks
LK=outputs/locks/webqsp_fair_queue
mkdir "$LK" 2>/dev/null || { echo "[fair_queue] already running"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
wait_free() {
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    total=$(nvidia-smi --query-gpu=memory.total --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    [ $((total - used)) -ge $1 ] && break; echo "[fair_queue] waiting for $1 MB free on GPU$GPU (free $((total - used))) $(date +%T)"; sleep 120
  done
}
while [ -d outputs/locks/webqsp_ft_queue2 ] || [ -d outputs/locks/webqsp_mask_queue ]; do sleep 60; done
until [ -f outputs/sft_webqsp_all.json ]; do sleep 30; done
echo "=== [1/3] Llama-2 full FT on ALL reachable train questions $(date +%T) ==="
if [ ! -f outputs/ckpt_sft_webqsp_full_llama2_all/config.json ]; then
  rm -rf outputs/ckpt_sft_webqsp_full_llama2_all; wait_free 55000
  python3 scripts/sft_webqsp.py "$GPU" --name sft_webqsp_full_llama2_all --full --base "$L2" --rows sft_webqsp_all.json > /tmp/sft_webqsp_full_llama2_all.log 2>&1 \
    || { echo "[FAILED] fair sft"; tail -20 /tmp/sft_webqsp_full_llama2_all.log; }
fi
export HGPRM_SUBGRAPH=1 VLLM_UTIL=0.3
echo "=== [2/3] eval under same-subgraph protocol $(date +%T) ==="
bash scripts/webqsp_eval.sh "$GPU" "$L2" llama2_zs_fair webqsp_fair_llama2_zs greedy,beam,masked 32000
[ -f outputs/ckpt_sft_webqsp_full_llama2_all/config.json ] && \
  bash scripts/webqsp_eval.sh "$GPU" outputs/ckpt_sft_webqsp_full_llama2_all sft_fair webqsp_fair_sft_llama2 greedy,beam,masked 32000
echo "=== [3/3] analyze $(date +%T) ==="
python3 scripts/analyze_webqsp_ft.py
echo "=== WEBQSP FAIR QUEUE DONE $(date +%T) ==="
