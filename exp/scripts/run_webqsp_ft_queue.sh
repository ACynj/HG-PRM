#!/bin/bash
# run_webqsp_ft_queue.sh — 公平微调对比的完整队列 (在 run_webqsp_ft.sh 的 Qwen-LoRA 流水线之后接续):
#   1) Qwen2.5-7B 全参数微调 (--full: 同 RoG 的训练制度 — 全部参数, 3 epochs, lr 2e-5, batch 16) → tag webqsp_sft_full
#   2) Llama-3.1-8B-Instruct: 零样本 (greedy + HG-PRM) → LoRA SFT → 评测 → tags webqsp_llama3_zs / webqsp_sft_llama3
#   3) 汇总 analyze_webqsp_ft.py → outputs/webqsp_ft_summary.json
# 说明: RoG 的基座 Llama-2-7b-chat 是 HF 门控模型 (服务器无 token, 403), 无法下载; 用论文已有的 Llama-3.1-8B 作为第二基座族.
# 用法: bash scripts/run_webqsp_ft_queue.sh <gpu>    日志 /tmp/webqsp_ft_queue.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-1}
mkdir -p outputs/locks
LK=outputs/locks/webqsp_ft_queue
mkdir "$LK" 2>/dev/null || { echo "[webqsp_ft_queue] already running (pid $(cat $LK/pid 2>/dev/null))"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
LLAMA=$(ls -d ~/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
wait_free() {  # wait_free <mb>
  while :; do
    used=$(nvidia-smi --query-gpu=memory.used --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    total=$(nvidia-smi --query-gpu=memory.total --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
    [ $((total - used)) -ge $1 ] && break; echo "[queue] waiting for $1 MB free on GPU$GPU (free $((total - used))) $(date +%T)"; sleep 120
  done
}
while [ -d outputs/locks/webqsp_ft ]; do sleep 60; done   # 等第一段 (Qwen LoRA) 流水线
echo "=== [0/3] Qwen2.5-7B LoRA eval (if pending) $(date +%T) ==="
if [ -f outputs/ckpt_sft_webqsp/adapter_model.safetensors ] && [ "$(wc -l < outputs/results_webqsp_sft.jsonl 2>/dev/null || echo 0)" -lt 330 ]; then
  bash scripts/webqsp_eval.sh "$GPU" outputs/ckpt_sft_webqsp sft_webqsp webqsp_sft
fi
echo "=== [1/3] Qwen2.5-7B full-parameter FT $(date +%T) ==="
if [ ! -f outputs/ckpt_sft_webqsp_full/config.json ]; then
  rm -rf outputs/ckpt_sft_webqsp_full; wait_free 55000
  python3 scripts/sft_webqsp.py "$GPU" --name sft_webqsp_full --full > /tmp/sft_webqsp_full.log 2>&1 \
    || { echo "[FAILED] full sft"; tail -20 /tmp/sft_webqsp_full.log; }
fi
[ -f outputs/ckpt_sft_webqsp_full/config.json ] && bash scripts/webqsp_eval.sh "$GPU" outputs/ckpt_sft_webqsp_full sft_full webqsp_sft_full
echo "=== [2/3] Llama-3.1-8B-Instruct $(date +%T) ==="
bash scripts/webqsp_eval.sh "$GPU" "$LLAMA" llama3_zs webqsp_llama3_zs
if [ ! -f outputs/ckpt_sft_webqsp_llama3/adapter_model.safetensors ]; then
  rm -rf outputs/ckpt_sft_webqsp_llama3; wait_free 40000
  python3 scripts/sft_webqsp.py "$GPU" --name sft_webqsp_llama3 --base "$LLAMA" > /tmp/sft_webqsp_llama3.log 2>&1 \
    || { echo "[FAILED] llama sft"; tail -20 /tmp/sft_webqsp_llama3.log; }
fi
[ -f outputs/ckpt_sft_webqsp_llama3/adapter_model.safetensors ] && \
  bash scripts/webqsp_eval.sh "$GPU" outputs/ckpt_sft_webqsp_llama3 sft_llama3 webqsp_sft_llama3 greedy,beam 36000 "$LLAMA"
echo "=== [3/3] analyze $(date +%T) ==="
python3 scripts/analyze_webqsp_ft.py
echo "=== WEBQSP FT QUEUE DONE $(date +%T) ==="
