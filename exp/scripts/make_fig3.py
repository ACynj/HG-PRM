#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/make_fig3.py — Fig.4: (a)测试时扩展曲线 (b)DPO训练结果
一行两图 (7.16×2.6in), 马卡龙配色, 与 make_results_v2.py (Fig.5) 同一字体/字号体系。
v2 (2026-12-30 精修): Δ 标签移到误差棒顶端之上 (原版忽略误差棒, 与误差棒/相邻组重叠);
    DPO 三行数值改为直接从 outputs/dpo_final_stats.json 计算 (mean±std, 与 Table 11 一致);
    Base/SFT 单次运行数值与 Table 11 (tab:dpo) 相同。
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_figs"

M_PINK, M_PISTACH, M_LEMON = "#F2A7B3", "#A9D6B8", "#F7E8A4"
M_LAVEND, M_CARAMEL = "#C8B8E8", "#E8C9A0"
D_PINK, D_PISTACH, D_LEMON = "#C05C78", "#4E8A6A", "#B8952E"
D_LAVEND, D_CARAMEL = "#7A5FA8", "#A67B4E"
D_BLUE = "#3F6AB0"
GREY = "#5A5A5A"
GRID = "#DDDDDD"

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "DejaVu Sans"], "font.size": 8.6,
    "axes.linewidth": 0.7, "axes.edgecolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY,
    "axes.labelcolor": "#222222", "text.color": "#222222",
    "pdf.fonttype": 42,
    # 行内数学斜体 (如 $n$) 也用 Nimbus Sans Italic, 避免混入 DejaVu
    "mathtext.fontset": "custom", "mathtext.it": "Nimbus Sans:italic",
    "mathtext.rm": "Nimbus Sans",
})
FS_TITLE, FS_TICK, FS_LEG, FS_ANN = 9.0, 7.8, 7.4, 7.4


def fmt_delta(d):
    """Δ 标签文本: 用真正的减号 (U+2212), 与正文排版一致。"""
    return f"Δ{d:+.1f}".replace("-", "\u2212")


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.6),
                                   gridspec_kw=dict(wspace=0.35))

    # ---------- (a) 测试时扩展曲线 (数值 = Table 2, tab:scaling) ----------
    Ns = [1, 2, 4, 8]
    sc = [36.2, 36.2, 39.4, 41.2]
    vr = [36.2, 39.4, 45.0, 47.5]
    ah = [36.2, 45.6, 55.0, 63.1]
    ax1.plot(Ns, sc, "-o", color=D_LEMON, lw=1.0, ms=3.0,
             markerfacecolor=M_LEMON, markeredgecolor=D_LEMON,
             label="SC@$n$")
    ax1.plot(Ns, vr, "-s", color=D_LAVEND, lw=1.0, ms=3.0,
             markerfacecolor=M_LAVEND, markeredgecolor=D_LAVEND,
             label="Verif-Rerank@$n$")
    ax1.plot(Ns, ah, "--D", color=D_CARAMEL, lw=1.2, ms=3.2,
             markerfacecolor=M_CARAMEL, markeredgecolor=D_CARAMEL,
             label="Any-hit oracle@$n$")
    ax1.axhline(84.4, color=D_PINK, lw=1.8, zorder=2)
    ax1.text(8.3, 82.4, "HG-PRM beam (ours): 84.4", fontsize=FS_ANN,
             color=D_PINK, weight="bold", ha="right", va="top")
    ax1.annotate("oracle ceiling\nat $n{=}8$", xy=(8, 63.1),
                 xytext=(4.0, 68.0), fontsize=FS_ANN, color=D_CARAMEL,
                 arrowprops=dict(arrowstyle="-", color=D_CARAMEL, lw=0.7))
    ax1.set_xticks(Ns)
    ax1.set_xticklabels(["1", "2", "4", "8"])
    ax1.set_xlim(0.6, 8.4)
    ax1.set_xlabel("Sampled trajectories $n$ (T=1.0)")
    ax1.set_ylabel("Hits@1 (%)")
    ax1.set_ylim(25, 107)
    ax1.grid(axis="y", lw=0.35, color=GRID, zorder=0)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=FS_LEG, frameon=False, loc="upper left",
               handlelength=1.3, labelspacing=0.3, borderpad=0.2,
               borderaxespad=0.3)
    ax1.set_title("(a) In-loop beats post-hoc ceiling",
                  fontsize=FS_TITLE, pad=5)

    # ---------- (b) DPO 训练结果 (mean±std over runs; 一审返修 5-6 seeds 终版) ----------
    dpo = json.loads((ROOT / "outputs" / "dpo_final_stats.json").read_text())
    # 每个运行: [all, seen, held-out, viol]

    def ms(runs, i, nd=1):
        """mean/std 分别四舍五入 (与 Table 11 相同位数), Δ 由取整后的均值相减。"""
        v = [r[i] for r in runs]
        return (round(statistics.mean(v), nd),
                round(statistics.stdev(v), nd) if len(v) > 1 else 0.0)

    o_seen, o_seen_sd = ms(dpo["outcome"], 1)
    o_held, o_held_sd = ms(dpo["outcome"], 2)
    o_viol, _ = ms(dpo["outcome"], 3, nd=2)
    p_seen, p_seen_sd = ms(dpo["process"], 1)
    p_held, p_held_sd = ms(dpo["process"], 2)
    p_viol, _ = ms(dpo["process"], 3, nd=2)
    c_seen, c_seen_sd = ms(dpo["combined"], 1)
    c_held, c_held_sd = ms(dpo["combined"], 2)
    c_viol, _ = ms(dpo["combined"], 3, nd=2)
    n_o, n_p, n_c = len(dpo["outcome"]), len(dpo["process"]), len(dpo["combined"])

    models = ["Base", "SFT", f"DPO\noutcome\n({n_o} runs)",
              f"DPO\nprocess\n({n_p} runs)", f"DPO\nproc+out\n({n_c} runs)"]
    seen = [39.8, 67.8, o_seen, p_seen, c_seen]            # Base/SFT: Table 11 单次运行
    held = [23.8, 54.8, o_held, p_held, c_held]
    viol = [1.32, 0.64, o_viol, p_viol, c_viol]
    seen_err = [0, 0, o_seen_sd, p_seen_sd, c_seen_sd]
    held_err = [0, 0, o_held_sd, p_held_sd, c_held_sd]
    x = np.arange(len(models))
    ekw = dict(lw=0.7, capsize=1.8, capthick=0.7, ecolor=GREY)
    ax2.bar(x - 0.19, seen, 0.36, color=M_PISTACH,
            edgecolor=D_PISTACH, lw=0.6, label="seen", zorder=3,
            yerr=seen_err, error_kw=ekw)
    ax2.bar(x + 0.19, held, 0.36, color=M_PINK,
            edgecolor=D_PINK, lw=0.6, label="held-out", zorder=3,
            yerr=held_err, error_kw=ekw)
    # Δ 标签: 放在该组"误差棒顶端"之上, 避免压误差棒 / 混入相邻组
    for xi, (s, h, se, he) in enumerate(zip(seen, held, seen_err, held_err)):
        ytop = max(s + se, h + he)
        ax2.text(xi, ytop + 2.8, fmt_delta(h - s), ha="center", va="bottom",
                 fontsize=FS_ANN, color=D_PINK, weight="bold")
    # 违规率折线(右轴)
    axv = ax2.twinx()
    axv.plot(x, viol, "-^", color=D_BLUE, lw=1.2, ms=3.6,
             markerfacecolor="#9DB8E8", markeredgecolor=D_BLUE,
             label="viol./q", zorder=5)
    axv.set_ylabel("Type violations / q", fontsize=8.0, color=D_BLUE)
    axv.set_ylim(0, 2.0)
    axv.tick_params(length=2.2, width=0.6, labelsize=FS_TICK, colors=D_BLUE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=FS_TICK - 1.0)
    ax2.set_ylabel("Hits@1 (%)")
    ax2.set_ylim(0, 125)
    ax2.set_xlim(-0.6, len(models) - 0.4)
    ax2.grid(axis="y", lw=0.35, color=GRID, zorder=0)
    ax2.set_axisbelow(True)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = axv.get_legend_handles_labels()
    ax2.legend(h2 + h1, l2 + l1, fontsize=FS_LEG, frameon=False,
               loc="upper left", handlelength=1.3, labelspacing=0.3,
               borderpad=0.2, borderaxespad=0.3)
    ax2.set_title("(b) DPO: process pairs cut violations",
                  fontsize=FS_TITLE, pad=5)

    for ax in (ax1, ax2):
        ax.tick_params(length=2.2, width=0.6, labelsize=FS_TICK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axv.spines["top"].set_visible(False)
    axv.spines["right"].set_color(D_BLUE)
    axv.spines["right"].set_linewidth(0.7)
    fig.savefig(OUT / "fig_training.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("fig_training.pdf (v2)")
    for name, s, h, v, se, he in zip(models, seen, held, viol, seen_err, held_err):
        print(f"  {name.replace(chr(10), ' '):22s} seen={s:5.1f}±{se:4.1f} "
              f"held={h:5.1f}±{he:4.1f} Δ={h - s:+.1f} viol={v:.2f}")


if __name__ == "__main__":
    main()
