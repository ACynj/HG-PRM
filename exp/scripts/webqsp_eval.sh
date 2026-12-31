#!/bin/bash
# webqsp_eval.sh — 在 WebQSP 168 题上评测一个策略 (与零样本那组完全相同的流水线), 然后关掉 vLLM
# 用法: bash scripts/webqsp_eval.sh <gpu> <model_dir> <served_name> <tag> [methods=greedy,beam] [mem_need_mb=36000] [base_model_dir]
#   model_dir 为 LoRA 适配器目录 (含 adapter_config.json) → 挂在 Qwen2.5-7B-Instruct 基座上;
#   否则视为完整模型目录直接服务. 缓存按 served_name 隔离 (cached_chat 的 "mod" 字段).
set -u
cd /mnt/ssd/ynj/pro3/exp || exit 1
GPU=$1; MDIR=$2; SERVED=$3; TAG=$4; METHODS=${5:-greedy,beam}; NEED=${6:-36000}; if [ -f "$MDIR/adapter_config.json" ]; then BASEM=${7:-/mnt/ssd/ynj/pro3/models/qwen2.5-7b}; else BASEM=${7:-$MDIR}; fi
export HGPRM_PROVIDER=local LOCAL_LLM_BASE_URL=http://localhost:${PORT:-8000}/v1 LOCAL_LLM_API_KEY=local
export HGPRM_MODEL=$SERVED HGPRM_ORDER_SEED=0
# 上下文长度: min(8192, 基座 max_position_embeddings) (Llama-2 为 4096)
MAXLEN=$(python3 -c "import json; print(min(8192, int(json.load(open('$BASEM/config.json')).get('max_position_embeddings', 8192))))")
# 显存守卫: 等到本卡空闲显存足够 (同卡上可能还有 DPO / GRPO 在跑)
while :; do
  used=$(nvidia-smi --query-gpu=memory.used --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
  total=$(nvidia-smi --query-gpu=memory.total --id=$GPU --format=csv,noheader,nounits | tr -d ' ')
  [ $((total - used)) -ge $NEED ] && break
  echo "[eval $TAG] waiting for ${NEED} MB free on GPU$GPU (free $((total - used))) $(date +%T)"; sleep 120
done
while ss -ltn 2>/dev/null | grep -q ":${PORT:-8000} "; do echo "[eval $TAG] port ${PORT:-8000} busy, waiting $(date +%T)"; sleep 30; done
if [ -f "$MDIR/adapter_config.json" ]; then
  CUDA_VISIBLE_DEVICES=$GPU setsid nohup python3 -m vllm.entrypoints.openai.api_server \
    --model "$BASEM" --served-model-name Qwen/Qwen2.5-7B-Instruct \
    --port ${PORT:-8000} --gpu-memory-utilization ${VLLM_UTIL:-0.35} --max-model-len $MAXLEN --no-enable-log-requests \
    --enable-lora --lora-modules ${SERVED}=$MDIR --max-lora-rank 64 > /tmp/vllm_${SERVED}.log 2>&1 &
else
  CUDA_VISIBLE_DEVICES=$GPU setsid nohup python3 -m vllm.entrypoints.openai.api_server \
    --model "$MDIR" --served-model-name "$SERVED" \
    --port ${PORT:-8000} --gpu-memory-utilization ${VLLM_UTIL:-0.35} --max-model-len $MAXLEN --no-enable-log-requests > /tmp/vllm_${SERVED}.log 2>&1 &
fi
VPID=$!
up=0
for i in $(seq 1 150); do
  curl -s http://localhost:${PORT:-8000}/v1/models 2>/dev/null | grep -q "\"$SERVED\"" && { up=1; break; }
  kill -0 $VPID 2>/dev/null || break
  sleep 5
done
if [ $up != 1 ]; then echo "[FAILED] vLLM ($SERVED) not up"; tail -25 /tmp/vllm_${SERVED}.log; kill $VPID 2>/dev/null; exit 1; fi
echo "[eval $TAG] vLLM up (pid $VPID) $(date +%T)"
python3 scripts/run_experiment.py --methods "$METHODS" --tag "$TAG" --domain webqsp --threads 8 > /tmp/webqsp_eval_${TAG}.log 2>&1 \
  || { echo "[FAILED] eval $TAG"; tail -20 /tmp/webqsp_eval_${TAG}.log; }
PG=$(ps -o pgid= -p $VPID 2>/dev/null | tr -d " "); kill $VPID 2>/dev/null; sleep 10
[ -n "$PG" ] && kill -9 -- -$PG 2>/dev/null; kill -9 $VPID 2>/dev/null; sleep 3   # 整个进程组 (含 VLLM::EngineCore)
for i in $(seq 1 20); do ss -ltn 2>/dev/null | grep -q ":$PORT " || break; sleep 3; done   # 等端口释放
echo "[eval $TAG] done $(date +%T): $(python3 -c "
import json; rows=[json.loads(l) for l in open('outputs/results_${TAG}.jsonl') if l.strip()]; print(len(rows), 'rows;', sum(1 for r in rows if 'error' in r), 'errors')")"
