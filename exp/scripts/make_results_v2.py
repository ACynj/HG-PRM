#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/make_results_v2.py — Fig.5 结果图 (2×2 布局, 与 Fig.4 同风格)
(a) 跳数稳定性 (b) 组合泛化 seen/held-out (c) 难度四分位 (d) 成本-精度前沿
所有数值直接从 outputs/results_main.jsonl (ordering seed 0) 计算, 无硬编码。
v3 (2026-12-30): 1×4 → 2×2, 消除 Δ 标签/图例/标题重叠; (d) 中 HG-PRM 与
    w/o LLM 坐标完全重合, 用空心方框叠加显示。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_figs"

M_PINK, M_PISTACH, M_LEMON = "#F2A7B3", "#A9D6B8", "#F7E8A4"
M_LAVEND, M_BLUE, M_CARAMEL = "#C8B8E8", "#9DB8E8", "#E8C9A0"
D = {"greedy": "#A67B4E", "sc": "#B8952E", "tokbon": "#7A5FA8",
     "beam": "#C05C78", "beam_symonly": "#4E8A6A", "beam_fused": "#3F6AB0"}
C = {"greedy": M_CARAMEL, "sc": M_LEMON, "tokbon": M_LAVEND,
     "beam": M_PINK, "beam_symonly": M_PISTACH, "beam_fused": M_BLUE}
GREY = "#5A5A5A"
GRID = "#DDDDDD"

# 与 make_fig3.py (Fig.4) 完全一致的字体设置
plt.rcParams.update({
    "font.family": ["Nimbus Sans", "DejaVu Sans"], "font.size": 8.0,
    "axes.linewidth": 0.7, "axes.edgecolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY,
    "axes.labelcolor": "#222222", "text.color": "#222222",
    "pdf.fonttype": 42,
    # 行内数学斜体 (如 $n$) 也用 Nimbus Sans Italic, 避免混入 DejaVu
    "mathtext.fontset": "custom", "mathtext.it": "Nimbus Sans:italic",
    "mathtext.rm": "Nimbus Sans",
})
FS_TITLE, FS_TICK, FS_LEG, FS_ANN = 8.4, 7.2, 6.8, 6.8

SHORT = {"greedy": "Greedy", "sc": "SC", "tokbon": "TokBoN",
         "beam": "HG-PRM", "beam_symonly": "w/o LLM", "beam_fused": "+HGNN"}
MKR = {"greedy": "o", "sc": "v", "tokbon": "D", "beam": "o",
       "beam_symonly": "s", "beam_fused": "^"}
HOPS = [2, 3, 4, 5]


def load(tag="main"):
    recs = [json.loads(l) for l in
            (ROOT / "outputs" / f"results_{tag}.jsonl").read_text().splitlines()]
    recs = [r for r in recs if "error" not in r]
    dedup = {}
    for r in recs:                       # 早期失败启动可能留下重复行
        dedup[(r["method"], r["qid"])] = r
    return list(dedup.values())


def acc(rs):
    return 100 * sum(r["correct"] for r in rs) / max(1, len(rs))


def style(ax):
    ax.tick_params(length=2.2, width=0.6, labelsize=FS_TICK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", lw=0.35, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def fmt_delta(d):
    """Δ 标签文本: 用真正的减号 (U+2212), 与正文排版一致。"""
    return f"Δ{d:+.1f}".replace("-", "\u2212")


def delta_style(d):
    """Δ 标签统一样式: 跌幅 >5 点用玫瑰色加粗, 其余灰色。"""
    big = d < -5
    return dict(color=D["beam"] if big else GREY,
                weight="bold" if big else "normal")


def panel_hops(ax, recs):
    order = ["greedy", "sc", "tokbon", "beam_fused", "beam_symonly", "beam"]
    for m in order:
        ys = [acc([r for r in recs if r["method"] == m and r["hop"] == h])
              for h in HOPS]
        if m == "beam_symonly":
            # 与 HG-PRM 在 hop 2/5 完全重合 → 空心大方块叠在最上层, 重合处可见"框中有圆点"
            ax.plot(HOPS, ys, marker="s", color=D[m], lw=1.1, ms=6.2,
                    label=SHORT[m], zorder=7, markerfacecolor="none",
                    markeredgecolor=D[m], markeredgewidth=1.0)
            continue
        ax.plot(HOPS, ys, marker=MKR[m], color=D[m],
                lw=1.6 if m == "beam" else 0.9,
                ms=4.0 if m == "beam" else 3.0,
                label=SHORT[m], zorder=6 if m == "beam" else 3,
                markerfacecolor=C[m], markeredgecolor=D[m],
                markeredgewidth=0.6)
    ax.set_xticks(HOPS)
    ax.set_xlim(1.75, 5.25)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Reasoning hops")
    ax.set_ylabel("Answer Hits@1 (%)")
    ax.legend(fontsize=FS_LEG, frameon=False, loc="lower right", ncol=2,
              columnspacing=0.8, handlelength=1.3, labelspacing=0.3,
              borderpad=0.2, borderaxespad=0.3)
    ax.set_title("(a) Accuracy vs. hops", fontsize=FS_TITLE, pad=5)


def panel_comp(ax, recs):
    ms = ["greedy", "sc", "tokbon", "beam_symonly", "beam_fused", "beam"]
    x = np.arange(len(ms))
    seen = [acc([r for r in recs if r["method"] == m and r["split_comp"] == "seen"])
            for m in ms]
    held = [acc([r for r in recs if r["method"] == m and r["split_comp"] == "heldout"])
            for m in ms]
    n_seen = sum(1 for r in recs if r["method"] == ms[0] and r["split_comp"] == "seen")
    n_held = sum(1 for r in recs if r["method"] == ms[0] and r["split_comp"] == "heldout")
    ax.bar(x - 0.19, seen, 0.36, color=M_PISTACH, edgecolor=D["beam_symonly"],
           lw=0.6, label=f"seen (n={n_seen})", zorder=3)
    ax.bar(x + 0.19, held, 0.36, color=M_PINK, edgecolor=D["beam"],
           lw=0.6, label=f"held-out (n={n_held})", zorder=3)
    for xi, (s, h) in enumerate(zip(seen, held)):
        ax.text(xi, max(s, h) + 3.0, fmt_delta(h - s), ha="center",
                va="bottom", fontsize=FS_ANN, **delta_style(h - s))
    ax.set_xticks(x)
    # (b) 的 x 刻度: 两行写法避免相邻标签相碰
    tick2 = {"w/o LLM": "w/o\nLLM", "+HGNN": "+\nHGNN"}
    ax.set_xticklabels([tick2.get(SHORT[m], SHORT[m]) for m in ms],
                       fontsize=FS_TICK - 0.4)
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.6, len(ms) - 0.4)
    ax.set_ylabel("Hits@1 (%)")
    ax.legend(fontsize=FS_LEG, frameon=False, loc="upper left", ncol=2,
              handlelength=1.1, columnspacing=0.8, borderpad=0.2,
              borderaxespad=0.3)
    ax.set_title("(b) Compositional split", fontsize=FS_TITLE, pad=5)


def panel_difficulty(ax, recs):
    qs = sorted(r["distract_avg"] for r in recs)
    n4 = len(qs) // 4

    def quart(v):
        if v <= qs[n4]: return "Q1"
        if v <= qs[2 * n4]: return "Q2"
        if v <= qs[3 * n4]: return "Q3"
        return "Q4"
    qs4 = ["Q1", "Q2", "Q3", "Q4"]
    ms4 = ["greedy", "sc", "tokbon", "beam"]
    w = 0.2
    for i, m in enumerate(ms4):
        ys = [acc([r for r in recs if r["method"] == m and quart(r["distract_avg"]) == q])
              for q in qs4]
        ax.bar(np.arange(4) + (i - 1.5) * w, ys, w - 0.02, color=C[m],
               edgecolor=D[m], lw=0.5, label=SHORT[m], zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1\n(easiest)", "Q2", "Q3", "Q4\n(hardest)"],
                       fontsize=FS_TICK)
    ax.set_xlim(-0.6, 3.95)
    ax.set_ylim(0, 118)
    # Q4 处 SC → HG-PRM 的倍数标注
    q4 = {m: acc([r for r in recs if r["method"] == m and quart(r["distract_avg"]) == "Q4"])
          for m in ms4}
    xb = 3.62
    ax.annotate("", xy=(xb, q4["beam"]), xytext=(xb, q4["sc"]),
                arrowprops=dict(arrowstyle="<->", color=D["beam"], lw=0.7,
                                shrinkA=0, shrinkB=0))
    ax.text(xb + 0.06, (q4["beam"] + q4["sc"]) / 2,
            f"{q4['beam'] / q4['sc']:.1f}×", fontsize=FS_ANN, color=D["beam"],
            weight="bold", ha="left", va="center")
    ax.set_xlabel("Same-relation distractors (quartile)")
    ax.set_ylabel("Hits@1 (%)")
    ax.legend(fontsize=FS_LEG, frameon=False, loc="upper right", ncol=2,
              handlelength=1.1, columnspacing=0.8, labelspacing=0.3,
              borderpad=0.2, borderaxespad=0.3)
    ax.set_title("(c) Distractor difficulty", fontsize=FS_TITLE, pad=5)


def panel_cost(ax, recs):
    pts = {}
    for m in ["greedy", "sc", "tokbon", "beam_symonly", "beam_fused", "beam"]:
        rs = [r for r in recs if r["method"] == m]
        calls = sum(r["n_llm_calls"] for r in rs) / len(rs)
        errs = (sum(r["type_violations"] + r["dead_ends"] for r in rs) / len(rs))
        pts[m] = (calls, acc(rs), errs)

    def size(er):
        return 12 + 28 * er

    # 标注: (dx, dy, ha, va) 数据坐标偏移; HG-PRM 与 w/o LLM 同点 → 左右各一
    offs = {"greedy": (0.0, -5.6, "center", "top"),
            "sc": (-2.4, 0.0, "right", "center"),
            "tokbon": (-2.4, 0.0, "right", "center"),
            "beam_symonly": (-1.6, 0.0, "right", "center"),
            "beam_fused": (1.5, -1.2, "left", "top"),
            "beam": (1.5, 1.2, "left", "bottom")}
    for m in ["sc", "tokbon", "greedy", "beam_fused"]:
        cx_, cy_, er = pts[m]
        ax.scatter(cx_, cy_, s=size(er), color=C[m], edgecolor=D[m], lw=0.9,
                   zorder=5, alpha=0.95)
    # 重合点: w/o LLM 空心方框 + HG-PRM 实心圆
    cx_, cy_, er = pts["beam_symonly"]
    ax.scatter(cx_, cy_, s=size(er) * 3.2, marker="s", facecolors="none",
               edgecolors=D["beam_symonly"], lw=1.2, zorder=8)
    cx_, cy_, er = pts["beam"]
    ax.scatter(cx_, cy_, s=size(er), color=C["beam"], edgecolor=D["beam"],
               lw=0.9, zorder=7)
    for m, (cx_, cy_, er) in pts.items():
        dx, dy, ha, va = offs[m]
        ax.annotate(SHORT[m], (cx_, cy_), xytext=(cx_ + dx, cy_ + dy),
                    ha=ha, va=va, fontsize=FS_ANN, color=D[m], weight="bold")
    # 气泡尺寸图例 (右下空白区)
    for er, yy in [(1.0, 6.0), (2.0, 15.5)]:
        ax.scatter(21.5, yy, s=size(er), facecolors="none",
                   edgecolors=GREY, lw=0.7, zorder=5)
        ax.text(23.2, yy, f"{er:.1f} error{'s' if er >= 1.5 else ''}/q",
                fontsize=FS_ANN, ha="left", va="center", color=GREY)
    ax.set_xlabel("LLM calls / question")
    ax.set_ylabel("Hits@1 (%)")
    ax.set_xlim(0, 32); ax.set_ylim(0, 100)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_title("(d) Cost–accuracy frontier", fontsize=FS_TITLE, pad=5)
    return pts


def main():
    recs = load()
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.6),
                             gridspec_kw=dict(wspace=0.32, hspace=0.44))
    panel_hops(axes[0, 0], recs)
    panel_comp(axes[0, 1], recs)
    panel_difficulty(axes[1, 0], recs)
    pts = panel_cost(axes[1, 1], recs)
    for ax in axes.ravel():
        style(ax)
    fig.savefig(OUT / "fig_results.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    # 把图中每个数值打印出来, 供审计脚本/正文核对
    print("fig_results.pdf (v3, 2x2) — plotted values:")
    for m, (c, a, e) in pts.items():
        print(f"  (d) {m:13s} calls={c:5.2f} acc={a:5.1f} errs/q={e:.2f}")


if __name__ == "__main__":
    main()
