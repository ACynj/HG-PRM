#!/bin/bash
# run_webqsp_ft.sh — 公平微调对比的一键流水线: 数据 → SFT → vLLM(LoRA) 评测 → 汇总
# 动机: RoG-7B 的 85% 来自 WebQSP 训练集微调; 这里用同一训练集的黄金路径 SFT 我们的步进策略,
#       再用与零样本那组完全相同的评测 (run_experiment.py --domain webqsp, greedy + beam=HG-PRM,
#       ordering seed 0, 同一 168 题) 得到 "微调 vs 微调" 的对比.
# 用法: bash scripts/run_webqsp_ft.sh <gpu>      日志 /tmp/webqsp_ft.log; 结果 outputs/webqsp_ft_summary.json
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=${1:-1}
mkdir -p outputs/locks
LK=outputs/locks/webqsp_ft
mkdir "$LK" 2>/dev/null || { echo "[webqsp_ft] already running (pid $(cat $LK/pid 2>/dev/null))"; exit 0; }
echo $$ > "$LK/pid"; trap 'rm -rf '"$LK" EXIT
echo "=== [1/4] SFT data $(date +%T) ==="
[ -f outputs/sft_webqsp.json ] || python3 scripts/build_webqsp_sft.py || exit 1
echo "=== [2/4] SFT $(date +%T) ==="
if [ ! -f outputs/ckpt_sft_webqsp/adapter_model.safetensors ]; then
  rm -rf outputs/ckpt_sft_webqsp
  CUDA_VISIBLE_DEVICES=$GPU python3 scripts/sft_webqsp.py "$GPU" > /tmp/sft_webqsp.log 2>&1 \
    || { echo "[FAILED] sft"; tail -20 /tmp/sft_webqsp.log; exit 1; }
fi
echo "=== [3/4] vLLM (base + LoRA sft_webqsp) + eval $(date +%T) ==="
export HGPRM_PROVIDER=local LOCAL_LLM_BASE_URL=http://localhost:8000/v1 LOCAL_LLM_API_KEY=local
export HGPRM_MODEL=sft_webqsp HGPRM_ORDER_SEED=0
CUDA_VISIBLE_DEVICES=$GPU nohup python3 -m vllm.entrypoints.openai.api_server \
  --model /mnt/ssd/ynj/pro3/models/Qwen2.5-7B-Instruct --served-model-name Qwen/Qwen2.5-7B-Instruct \
  --port 8000 --gpu-memory-utilization 0.35 --max-model-len 8192 --no-enable-log-requests \
  --enable-lora --lora-modules sft_webqsp=/mnt/ssd/ynj/pro3/exp/outputs/ckpt_sft_webqsp \
  --max-lora-rank 64 > /tmp/vllm_sft.log 2>&1 &
VPID=$!
up=0
for i in $(seq 1 150); do
  curl -s http://localhost:8000/v1/models 2>/dev/null | grep -q "sft_webqsp" && { up=1; break; }
  kill -0 $VPID 2>/dev/null || break
  sleep 5
done
if [ $up != 1 ]; then echo "[FAILED] vLLM not up"; tail -25 /tmp/vllm_sft.log; kill $VPID 2>/dev/null; exit 1; fi
echo "vLLM up (pid $VPID) $(date +%T)"
python3 scripts/run_experiment.py --methods greedy,beam --tag webqsp_sft --domain webqsp --threads 8 > /tmp/webqsp_sft_eval.log 2>&1 \
  || { echo "[FAILED] eval"; tail -20 /tmp/webqsp_sft_eval.log; }
kill $VPID 2>/dev/null; sleep 8
echo "=== [4/4] analyze $(date +%T) ==="
python3 scripts/analyze_webqsp_ft.py
echo "=== WEBQSP FT DONE $(date +%T) ==="
