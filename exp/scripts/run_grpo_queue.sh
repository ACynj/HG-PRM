#!/bin/bash
# run_grpo_queue.sh — 审稿 R1-5: GRPO 队列, 多 GPU 可并行认领, 每个 worker 训完后评测未评测的 ckpt
# 用法: [RUNS="0:outcome 0:process"] [WAIT_CMD='<bash 条件>'] [ITERS=10] bash scripts/run_grpo_queue.sh <gpu>
#   RUNS     形如 "<seed>:<variant>" 的列表 (默认 6 个: mixed/outcome/process 各 2 seeds; 顺序即优先级)
#   WAIT_CMD 为真时一直等待; 缺省 = 本卡上还有任何进程时先等 (避免与同卡上正在跑的任务撞显存).
#            显式传 WAIT_CMD 可覆盖 (例如等某个 pid 结束, 或等高优先级 run 全部出 ckpt).
# 两层锁 (outputs/locks/):
#   grpo_<v>_s<seed>/pid   run 级认领: 已有 ckpt / 被存活进程认领 的 run 跳过; pid 已死视为失效可接管
#   gpu<N>_grpo/pid        本卡 GRPO 互斥 (~58 GB, 一卡同时只跑一个); 评测只需 ~16 GB, 不受此锁限制
set -u
cd /mnt/ssd/ynj/pro3/exp
GPU=${1:-0}
ITERS=${ITERS:-10}
RUNS=${RUNS:-"0:mixed 0:outcome 0:process 1:mixed 1:outcome 1:process"}
WAIT_CMD=${WAIT_CMD:-'nvidia-smi --query-compute-apps=pid --id=$GPU --format=csv,noheader | grep -q "[0-9]"'}
mkdir -p outputs/locks
MINE=""
for spec in $RUNS; do
  seed=${spec%%:*}; v=${spec##*:}; nm=${v}_s${seed}; lk=outputs/locks/grpo_${nm}
  [ -f outputs/ckpt_grpo_${nm}/adapter_model.safetensors ] && { rm -rf "$lk"; echo "[skip] grpo_${nm} exists"; continue; }
  if [ -d "$lk" ]; then
    opid=$(cat "$lk/pid" 2>/dev/null)
    if [ -n "$opid" ] && kill -0 "$opid" 2>/dev/null; then echo "[claimed] grpo_${nm} by pid $opid"; continue; fi
    echo "[stale-lock] grpo_${nm} (pid ${opid:-?} dead) -> taking over"; rm -rf "$lk"
  fi
  # 进入条件 (缺省: 本卡空出来)
  while eval "$WAIT_CMD"; do sleep 60; done
  # 本卡 GRPO 互斥
  gm=outputs/locks/gpu${GPU}_grpo
  while ! mkdir "$gm" 2>/dev/null; do
    gp=$(cat "$gm/pid" 2>/dev/null)
    if [ -n "$gp" ] && kill -0 "$gp" 2>/dev/null; then sleep 60; else rm -rf "$gm"; fi
  done
  echo $$ > "$gm/pid"
  mkdir "$lk" 2>/dev/null || { echo "[claimed] grpo_${nm} (race)"; rm -rf "$gm"; continue; }
  echo "=== [grpo] ${nm} $(date +%H:%M) ==="
  CUDA_VISIBLE_DEVICES=$GPU python3 scripts/grpo_run.py $seed $v $ITERS $GPU 8 > /tmp/grpo_${v}_s${seed}.log 2>&1 &
  tp=$!; echo $tp > "$lk/pid"
  wait $tp && { rm -rf "$lk" outputs/locks/failed_grpo_${nm}; MINE="$MINE $nm"; } \
    || { echo "[FAILED] grpo_${nm}"; rm -rf "$lk"; touch outputs/locks/failed_grpo_${nm}; }
  rm -rf "$gm"
done
[ -z "$MINE" ] && { echo "=== GRPO WORKER $GPU: nothing to do ==="; exit 0; }
echo "=== [eval] trained by worker $GPU:$MINE $(date +%H:%M) ==="
# 评测所有 "有 ckpt 但还没进 results_grpo_seeds.jsonl" 的 run (flock 串行化)
flock /tmp/grpo_eval.lock bash -c '
  cd /mnt/ssd/ynj/pro3/exp
  todo=""
  for nm in $(ls -d outputs/ckpt_grpo_*/ 2>/dev/null | sed "s#.*ckpt_grpo_##; s#/##"); do
    [ -f outputs/ckpt_grpo_${nm}/adapter_model.safetensors ] || continue
    grep -q "\"model\": \"grpo_${nm}\"" outputs/results_grpo_seeds.jsonl 2>/dev/null || todo="$todo $nm"
  done
  echo "todo:$todo"
  [ -n "$todo" ] && CUDA_VISIBLE_DEVICES='"$GPU"' python3 scripts/eval_grpo.py $todo
' > /tmp/grpo_eval_gpu${GPU}.log 2>&1
grep "todo:\|Acc\|=====" /tmp/grpo_eval_gpu${GPU}.log | tail -30
echo "=== GRPO WORKER $GPU DONE $(date +%H:%M) ==="
