#!/bin/bash
# report_training_scale.sh — 生成给人看的结果/进度报告 outputs/REPORT_20261231.md
# 用法: bash scripts/report_training_scale.sh [loop]   (loop = 每 10 分钟刷新一次, 全部评完且无进程后退出)
cd /mnt/ssd/ynj/pro3/exp || exit 1
OUT=outputs
REP=$OUT/REPORT_20261231.md
DPO="big_combined_s0 big_outcome_s0 big_process_s0 big_combined_s1 big_outcome_s1 big_process_s1 big_combined_s2 big_outcome_s2 big_process_s2"
GRPO="mixed_s0 outcome_s0 process_s0 mixed_s1 outcome_s1 process_s1"
mkdir -p /tmp/gpu_watch/workers
alive() { local p; p=$(cat "$1/pid" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }
evald() { grep -q "\"model\": \"$1\"" "$OUT/$2" 2>/dev/null; }
row_dpo() {  # nm
  local nm=$1 res
  if evald "dpo_$nm" results_dpo_seeds.jsonl; then res="✅ 评完"
  elif [ -f $OUT/ckpt_dpo_$nm/adapter_model.safetensors ]; then res="🟡 训完, 待评测"
  elif alive $OUT/locks/dpo_$nm; then res="🔵 训练中 $(tail -c 400 /tmp/dpo_big_${nm#big_}.log 2>/dev/null | tr '\r' '\n' | grep -o '[0-9]*/[0-9]* \[[0-9:]*<[0-9:]*' | tail -1)"
  elif [ -f $OUT/locks/failed_dpo_$nm ]; then res="❌ 失败 (见 /tmp/dpo_big_${nm#big_}.log)"
  else res="⏳ 排队"; fi
  echo "| DPO $nm | $res |"
}
row_grpo() {
  local nm=$1 res it
  if evald "grpo_$nm" results_grpo_seeds.jsonl; then res="✅ 评完"
  elif [ -f $OUT/ckpt_grpo_$nm/adapter_model.safetensors ]; then res="🟡 训完, 待评测"
  elif alive $OUT/locks/grpo_$nm; then it=$(grep -c '"iter"' /tmp/grpo_${nm/_s/_s}.log 2>/dev/null); res="🔵 训练中 第 $((it+1))/10 轮"
  elif [ -f $OUT/locks/failed_grpo_$nm ]; then res="❌ 失败 (见 /tmp/grpo_$nm.log)"
  else res="⏳ 排队"; fi
  echo "| GRPO $nm | $res |"
}
write_report() {
  {
    echo "# HG-PRM 新实验 C/D 结果报告  —  更新于 $(date '+%Y-%m-%d %H:%M')"
    echo
    echo "A (提示词扫描) 和 B (RoG 同题对比 + 全测试集复现) 已完成并写入论文. 本报告只覆盖 C (扩大 DPO) 与 D (GRPO)."
    echo
    echo "## 进度"
    echo
    echo "| run | 状态 |"; echo "|---|---|"
    for nm in $DPO; do row_dpo $nm; done
    for nm in $GRPO; do row_grpo $nm; done
    echo
    echo "## GPU 现状"
    echo
    echo '```'; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader; echo '```'
    echo "运行中: $(ps -eo cmd | grep -E '^python3 scripts/(grpo_run|dpo_seed_run_big|eval_grpo|eval_dpo_seeds)' | sed 's/python3 scripts\///' | cut -c1-40 | tr '\n' ';')"
    echo
    echo "## 已评测结果 (mean±std over seeds; 由 analyze_training_scale.py 生成)"
    echo '```'
    python3 scripts/analyze_training_scale.py 2>&1 | grep -v "^$"
    echo '```'
    if [ -f $OUT/training_scale_summary.json ]; then python3 scripts/make_table_trainscale.py >/dev/null 2>&1 && echo "LaTeX 表格: outputs/table_trainscale.tex"; fi
    echo
    echo "## 公平微调对比 (WebQSP: 用 RoG 的训练集黄金路径 SFT 我们的步进策略, 再加 HG-PRM; 同一 168 题)"
    echo
    echo "配置: Qwen2.5-7B 零样本 / SFT-LoRA / SFT-全参数; Llama-3.1-8B 零样本 / SFT-LoRA; **Llama-2-7B-chat (RoG 的基座) 零样本 / SFT-LoRA / SFT-全参数(同 RoG 制度)**; 每个都评 greedy 与 greedy+HG-PRM."
    echo
    if [ -f $OUT/webqsp_ft_summary.json ]; then
      echo '```'; python3 scripts/analyze_webqsp_ft.py 2>&1; echo '```'
    fi
    if alive $OUT/locks/webqsp_ft || alive $OUT/locks/webqsp_ft_queue; then
      for lk in webqsp_ft webqsp_ft_queue webqsp_ft_queue2; do
        alive $OUT/locks/$lk && echo "🔵 $lk 运行中 $(date +%T): $(grep -v '^$' /tmp/$lk.log 2>/dev/null | tail -1)"
      done
      echo "   SFT 进度: $(for f in /tmp/sft_webqsp.log /tmp/sft_webqsp_full.log /tmp/sft_webqsp_llama3.log /tmp/sft_webqsp_llama2.log /tmp/sft_webqsp_full_llama2.log; do [ -f $f ] && echo -n "$(basename $f .log)=$(tail -c 300 $f | tr '\r' '\n' | grep -o '[0-9]*/[0-9]* \[' | tail -1 | tr -d ' [') "; done)"
    elif [ ! -f $OUT/webqsp_ft_summary.json ]; then
      echo "⏳ 未开始 / 未完成 (日志 /tmp/webqsp_ft.log: $(tail -1 /tmp/webqsp_ft.log 2>/dev/null))"
    fi
    echo
    echo "## 日志"
    echo "- DPO 队列: /tmp/dpo_big_queue*.log, /tmp/hgprm_worker_gpu1.log; 单 run: /tmp/dpo_big_<variant>_s<seed>.log"
    echo "- GRPO: /tmp/hgprm_core_gpu0.log /tmp/hgprm_extra_gpu0.log; 单 run: /tmp/grpo_<variant>_s<seed>.log (每轮一行 JSON)"
    echo "- 评测: /tmp/dpo_big_eval_gpu*.log, /tmp/grpo_eval_gpu*.log"
    echo "- 看门狗: /tmp/gpu_watch_hgprm.log; 事后回队 (其他用户任务): /mnt/ssd/ynj/queue_after_hgprm.log"
  } > $REP.tmp && mv $REP.tmp $REP
}
if [ "${1:-}" = loop ]; then
  while :; do
    write_report
    alldone=1
    for nm in $DPO; do evald "dpo_$nm" results_dpo_seeds.jsonl || [ -f $OUT/locks/failed_dpo_$nm ] || alldone=0; done
    for nm in $GRPO; do evald "grpo_$nm" results_grpo_seeds.jsonl || [ -f $OUT/locks/failed_grpo_$nm ] || alldone=0; done
    pgrep -f "grpo_run.py|dpo_seed_run_big.py|eval_grpo.py|eval_dpo_seeds.py|run_grpo_queue.sh|run_dpo_big_queue.sh|hgprm_worker.sh" >/dev/null && alldone=0
    [ $alldone = 1 ] && { echo "$(date +%T) all done; report loop exit" >> /tmp/report_loop.log; break; }
    sleep 600
  done
else
  write_report; echo "-> $REP"
fi
