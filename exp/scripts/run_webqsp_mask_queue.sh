#!/bin/bash
# run_webqsp_mask_queue.sh — 补救实验 ③: 对所有 WebQSP 策略补评 "masked greedy" (greedy + 在环屏蔽, 不用 beam 的候选提议接口)
#   每个策略只跑 method=masked, 结果追加到它原来的 results tag 文件; 评测脚本的显存守卫会等卡上有空余.
# 用法: bash scripts/run_webqsp_mask_queue.sh <gpu>    日志 /tmp/webqsp_mask_queue.log
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-1}
L2=/mnt/ssd/ynj/pro3/models/Llama-2-7b-chat-hf
L3=$(ls -d ~/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
mkdir -p outputs/locks
LK=outputs/locks/webqsp_mask_queue
mkdir "$LK" 2>/dev/null || { echo "[mask_queue] already running"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
export VLLM_UTIL=0.25
# 等微调队列 2 和 Llama-2 零样本补跑结束 (它们占用 8000 端口)
while [ -d outputs/locks/webqsp_ft_queue2 ]; do sleep 60; done
t0=$(date +%s)
until [ "$(wc -l < outputs/results_webqsp_llama2_zs.jsonl 2>/dev/null || echo 0)" -ge 336 ] || [ $(( $(date +%s) - t0 )) -gt 3600 ]; do sleep 60; done
run() {  # run <model_dir> <served> <tag> [base]
  echo "=== [masked] $3 $(date +%T) ==="
  PORT=8000 bash scripts/webqsp_eval.sh "$GPU" "$1" "$2" "$3" masked 26000 "${4:-}"
}
run /mnt/ssd/ynj/pro3/models/qwen2.5-7b "Qwen/Qwen2.5-7B-Instruct" webqsp   # 默认服务名 → 与原零样本结果共用缓存
run outputs/ckpt_sft_webqsp sft_webqsp webqsp_sft /mnt/ssd/ynj/pro3/models/qwen2.5-7b
run outputs/ckpt_sft_webqsp_full sft_full webqsp_sft_full
[ -d "$L3" ] && run "$L3" llama3_zs webqsp_llama3_zs
[ -f outputs/ckpt_sft_webqsp_llama3/adapter_model.safetensors ] && run outputs/ckpt_sft_webqsp_llama3 sft_llama3 webqsp_sft_llama3 "$L3"
[ -f "$L2/model.safetensors.index.json" ] && run "$L2" llama2_zs webqsp_llama2_zs
[ -f outputs/ckpt_sft_webqsp_llama2/adapter_model.safetensors ] && run outputs/ckpt_sft_webqsp_llama2 sft_llama2 webqsp_sft_llama2 "$L2"
[ -f outputs/ckpt_sft_webqsp_full_llama2/config.json ] && run outputs/ckpt_sft_webqsp_full_llama2 sft_full_llama2 webqsp_sft_full_llama2
echo "=== MASK QUEUE DONE $(date +%T) ==="
python3 scripts/analyze_webqsp_ft.py
