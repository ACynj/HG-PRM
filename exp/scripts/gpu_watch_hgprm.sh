#!/bin/bash
# gpu_watch_hgprm.sh — 看门狗 (用户要求: 时刻注意 GPU 是否空闲, 优先跑 HG-PRM)
# 每分钟巡检: 某张卡连续 2 次没有任何进程且显存 < 2 GB 视为空闲, 且该卡上没有我们的 worker;
# 若 HG-PRM 还有 未训完且未认领 的 DPO / GRPO run, 就在该卡上启动 scripts/hgprm_worker.sh (先 DPO 后 GRPO).
# 只用真正空闲的卡, 不动任何人的任务. 13 个 ckpt (9 DPO + 4 GRPO) 全部训完后自动退出.
# 日志: /tmp/gpu_watch_hgprm.log
cd /mnt/ssd/ynj/pro3/exp || exit 1
# 本机 CUDA 默认按速度编号 (CUDA 2 = nvidia-smi 的 4 号卡); 强制按 PCI 序号, 使 CUDA_VISIBLE_DEVICES=N 与 nvidia-smi 一致 (子进程继承)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p /tmp/gpu_watch
exec >> /tmp/gpu_watch_hgprm.log 2>&1
echo "$(date +%T) watcher started (pid $$)"

alive() { local p; p=$(cat "$1/pid" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }

work_left() {  # 还有 未训完且未被存活进程认领 的 run ?
  local nm
  for nm in big_combined_s0 big_outcome_s0 big_process_s0 big_combined_s1 big_outcome_s1 big_process_s1 \
            big_combined_s2 big_outcome_s2 big_process_s2; do
    [ -f outputs/ckpt_dpo_$nm/adapter_model.safetensors ] && continue
    [ -f outputs/locks/failed_dpo_$nm ] && continue
    [ -d outputs/locks/dpo_$nm ] && alive outputs/locks/dpo_$nm && continue
    return 0
  done
  for nm in mixed_s0 outcome_s0 process_s0 mixed_s1 outcome_s1 process_s1; do
    [ -f outputs/ckpt_grpo_$nm/adapter_model.safetensors ] && continue
    [ -f outputs/locks/failed_grpo_$nm ] && continue
    [ -d outputs/locks/grpo_$nm ] && alive outputs/locks/grpo_$nm && continue
    return 0
  done
  return 1
}

while :; do
  n_dpo=$(ls outputs/ckpt_dpo_big_*/adapter_model.safetensors 2>/dev/null | wc -l)
  n_grpo=$(ls outputs/ckpt_grpo_*/adapter_model.safetensors 2>/dev/null | wc -l)
  if [ "$n_dpo" -ge 9 ] && [ "$n_grpo" -ge 6 ] && ! pgrep -f "grpo_run.py|dpo_seed_run_big.py" >/dev/null; then
    echo "$(date +%T) all 15 ckpts trained; watcher exit"; break
  fi
  if ! work_left && ! pgrep -f "grpo_run.py|dpo_seed_run_big.py|hgprm_worker.sh" >/dev/null; then
    echo "$(date +%T) nothing left to claim and nothing running; watcher exit"; break
  fi
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | sort -u)
  while IFS=, read -r idx uuid mem; do
    idx=$(echo $idx); uuid=$(echo $uuid); mem=$(echo $mem | tr -dc 0-9)
    f=/tmp/gpu_watch/idle_$idx
    # SKIP_GPUS (如 "4"): 别人的队列在循环补任务的卡, 空档期看着空闲但马上会被填上, 不去抢
    case " ${SKIP_GPUS:-} " in *" $idx "*) echo 0 > "$f"; continue;; esac
    if echo "$apps" | grep -qx "$uuid" || [ "$mem" -gt 2000 ]; then echo 0 > "$f"; continue; fi
    c=$(( $(cat "$f" 2>/dev/null || echo 0) + 1 )); echo "$c" > "$f"
    [ "$c" -ge 2 ] || continue
    busy=0
    for w in /tmp/gpu_watch/worker_$idx /tmp/gpu_watch/workers/$idx.*; do   # 新旧两种登记方式都认
      [ -f "$w" ] || continue
      wp=$(cat "$w" 2>/dev/null); [ -n "$wp" ] && kill -0 "$wp" 2>/dev/null && { busy=1; break; }
    done
    [ "$busy" = 1 ] && continue
    if work_left; then
      echo "$(date +%T) GPU$idx idle (no compute apps, ${mem} MiB) -> start HG-PRM worker"
      nohup setsid bash scripts/hgprm_worker.sh "$idx" both > /tmp/hgprm_worker_gpu$idx.log 2>&1 &
      sleep 120   # 等 worker 起来 (登记 + 模型加载), 再继续巡检
      echo 0 > "$f"
    else
      echo "$(date +%T) GPU$idx idle but nothing left to claim"
      echo 0 > "$f"
    fi
  done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader)
  sleep 60
done
