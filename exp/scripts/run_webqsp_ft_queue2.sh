#!/bin/bash
# run_webqsp_ft_queue2.sh — 公平微调对比第二段: 与 RoG 完全相同的基座 Llama-2-7b-chat-hf
#   (NousResearch 的逐文件非门控镜像; RoG 的 config 与其一致, 仅 vocab 32000 -> 32004 多了 RoG 自己加的特殊 token)
#   0) 等第一段队列 (run_webqsp_ft_queue.sh) 结束
#   1) 零样本 greedy + HG-PRM                       → tag webqsp_llama2_zs
#   2) LoRA SFT → 评测                              → tag webqsp_sft_llama2
#   3) 全参数 SFT (同 RoG 制度) → 评测              → tag webqsp_sft_full_llama2
#   4) 汇总 analyze_webqsp_ft.py
# 用法: bash scripts/run_webqsp_ft_queue2.sh <gpu>    日志 /tmp/webqsp_ft_queue2.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-1}
L2=/mnt/ssd/ynj/pro3/models/Llama-2-7b-chat-hf
mkdir -p outputs/locks
LK=outputs/locks/webqsp_ft_queue2
mkdir "$LK" 2>/dev/null || { echo "[webqsp_ft_queue2] already running (pid $(cat $LK/pid 2>/dev/null))"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
wait_free() {
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    total=$(nvidia-smi --query-gpu=memory.total --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    [ $((total - used)) -ge $1 ] && break; echo "[queue2] waiting for $1 MB free on GPU$GPU (free $((total - used))) $(date +%T)"; sleep 120
  done
}
while [ -d outputs/locks/webqsp_ft_queue ]; do sleep 60; done
[ -f "$L2/model.safetensors.index.json" ] || { echo "[FAILED] $L2 incomplete"; exit 1; }
echo "=== [1/4] Llama-2-7b-chat zero-shot $(date +%T) ==="
bash scripts/webqsp_eval.sh "$GPU" "$L2" llama2_zs webqsp_llama2_zs
echo "=== [2/4] Llama-2 LoRA SFT $(date +%T) ==="
if [ ! -f outputs/ckpt_sft_webqsp_llama2/adapter_model.safetensors ]; then
  rm -rf outputs/ckpt_sft_webqsp_llama2; wait_free 40000
  python3 scripts/sft_webqsp.py "$GPU" --name sft_webqsp_llama2 --base "$L2" > /tmp/sft_webqsp_llama2.log 2>&1 \
    || { echo "[FAILED] llama2 lora sft"; tail -20 /tmp/sft_webqsp_llama2.log; }
fi
[ -f outputs/ckpt_sft_webqsp_llama2/adapter_model.safetensors ] && \
  bash scripts/webqsp_eval.sh "$GPU" outputs/ckpt_sft_webqsp_llama2 sft_llama2 webqsp_sft_llama2 greedy,beam 36000 "$L2"
echo "=== [3/4] Llama-2 full-parameter SFT (RoG's regime) $(date +%T) ==="
if [ ! -f outputs/ckpt_sft_webqsp_full_llama2/config.json ]; then
  rm -rf outputs/ckpt_sft_webqsp_full_llama2; wait_free 55000
  python3 scripts/sft_webqsp.py "$GPU" --name sft_webqsp_full_llama2 --full --base "$L2" > /tmp/sft_webqsp_full_llama2.log 2>&1 \
    || { echo "[FAILED] llama2 full sft"; tail -20 /tmp/sft_webqsp_full_llama2.log; }
fi
[ -f outputs/ckpt_sft_webqsp_full_llama2/config.json ] && \
  bash scripts/webqsp_eval.sh "$GPU" outputs/ckpt_sft_webqsp_full_llama2 sft_full_llama2 webqsp_sft_full_llama2
echo "=== [4/4] analyze $(date +%T) ==="
python3 scripts/analyze_webqsp_ft.py
echo "=== WEBQSP FT QUEUE2 DONE $(date +%T) ==="
