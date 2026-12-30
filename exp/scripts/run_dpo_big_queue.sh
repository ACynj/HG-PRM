#!/bin/bash
# run_dpo_big_queue.sh — 审稿 R1-5: 扩大训练集 DPO 队列 (3 变体 × 3 seeds), 多 GPU 可并行认领
# 用法: DPO_BIG_CAP=0 bash scripts/run_dpo_big_queue.sh <gpu>
# 认领: outputs/locks/dpo_big_<v>_s<seed>/ 目录 (mkdir 原子; 里面记训练进程 pid).
#   已有 ckpt 的 run 跳过; 已被别的 worker 认领 (且其 pid 存活) 的 run 跳过; pid 已死的认领视为失效可抢占.
# 本 worker 训完后只评测自己训的 run (以及所有已有 ckpt 但尚未评测的 run), 不等别的 worker.
set -u
cd /mnt/ssd/ynj/pro3/exp
GPU=${1:-0}
SEEDS=${SEEDS:-"0 1 2"}
VARIANTS=${VARIANTS:-"combined outcome process"}
mkdir -p outputs/locks
MINE=""
for seed in $SEEDS; do
  for v in $VARIANTS; do
    nm=big_${v}_s${seed}; lk=outputs/locks/dpo_${nm}
    [ -f outputs/ckpt_dpo_${nm}/adapter_model.safetensors ] && { rm -rf "$lk"; echo "[skip] $nm exists"; continue; }
    if [ -d "$lk" ]; then
      opid=$(cat "$lk/pid" 2>/dev/null)
      if [ -n "$opid" ] && kill -0 "$opid" 2>/dev/null; then echo "[claimed] $nm by pid $opid"; continue; fi
      echo "[stale-lock] $nm (pid ${opid:-?} dead) -> taking over"; rm -rf "$lk"
    fi
    mkdir "$lk" 2>/dev/null || { echo "[claimed] $nm (race)"; continue; }
    echo "=== [train] $nm $(date +%H:%M) ==="
    python3 scripts/dpo_seed_run_big.py $seed $GPU $v > /tmp/dpo_big_${v}_s${seed}.log 2>&1 &
    tp=$!; echo $tp > "$lk/pid"
    wait $tp && { rm -rf "$lk" outputs/locks/failed_dpo_${nm}; MINE="$MINE $nm"; } \
      || { echo "[FAILED] $nm"; rm -rf "$lk"; touch outputs/locks/failed_dpo_${nm}; }
  done
done
[ -z "$MINE" ] && { echo "=== DPO BIG WORKER $GPU: nothing to do ==="; exit 0; }
echo "=== [eval] trained by worker $GPU:$MINE $(date +%H:%M) ==="
# 评测所有 "有 ckpt 但还没进 results_dpo_seeds.jsonl" 的 run (flock 串行化, 避免多 worker 重复评测)
flock /tmp/dpo_eval.lock bash -c '
  cd /mnt/ssd/ynj/pro3/exp
  todo=""
  for nm in '"$(for s in 0 1 2; do for v in combined outcome process; do echo -n "big_${v}_s${s} "; done; done)"'; do
    [ -f outputs/ckpt_dpo_${nm}/adapter_model.safetensors ] || continue
    grep -q "\"model\": \"dpo_${nm}\"" outputs/results_dpo_seeds.jsonl 2>/dev/null || todo="$todo $nm"
  done
  echo "todo:$todo"
  [ -n "$todo" ] && CUDA_VISIBLE_DEVICES='"$GPU"' python3 scripts/eval_dpo_seeds.py $todo
' > /tmp/dpo_big_eval_gpu${GPU}.log 2>&1
grep "todo:\|Acc\|=====" /tmp/dpo_big_eval_gpu${GPU}.log | tail -30
echo "=== DPO BIG WORKER $GPU DONE $(date +%H:%M) ==="
