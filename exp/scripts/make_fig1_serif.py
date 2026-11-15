#!/usr/bin/env python3
"""Fig.1 动机图 — Source Han Serif Heavy + 高信息密度精致版"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import os
for f in os.listdir(os.path.expanduser("~/.fonts")):
    if f.endswith(('.otf','.ttf')):
        fm.fontManager.addfont(os.path.join(os.path.expanduser("~/.fonts"), f))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

SERIF = "Source Han Serif CN"   # Heavy weight
SANS  = "Source Sans 3"
plt.rcParams.update({"font.family": SANS, "pdf.fonttype": 42})

# 马卡龙配色
C = {"bg_a": "#FDF2F4", "bg_b": "#F0F8F2", "pink": "#F2A7B3", "pistach": "#A9D6B8",
     "lemon": "#F7E8A4", "lavend": "#C8B8E8", "blue": "#9DB8E8", "caramel": "#E8C9A0",
     "red": "#B03A48", "green": "#2E5E44", "grey": "#4A4A4A", "blue_d": "#33568C",
     "dark": "#1A1A1A"}

fig, ax = plt.subplots(figsize=(3.5, 4.15))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

def rbox(x, y, w, h, fc, ec, lw=1.0, r=0.012):
    ax.add_patch(FancyBboxPatch((x,y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=2))

def arr(x1,y1,x2,y2,c="#4A4A4A",lw=1.2,ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>",
        color=c, lw=lw, linestyle=ls, mutation_scale=10, zorder=3, shrinkA=1, shrinkB=1))

def txt(x, y, s, fs=6, c="#1A1A1A", w="normal", ha="center", font=None, bg=True):
    kw = dict(ha=ha, va="center", fontsize=fs, color=c, weight=w, zorder=5)
    if font: kw["fontfamily"] = font
    if bg: kw["bbox"] = dict(fc="white", ec="none", alpha=0.85, pad=0.5)
    ax.text(x, y, s, **kw)

# ============ (a) CURRENT: Structure-Blind ============
rbox(0.02, 0.535, 0.96, 0.44, C["bg_a"], C["red"], 1.2)
txt(0.5, 0.955, "(a) Current: Structure-Blind Supervision",
    fs=7.5, c=C["red"], w="bold", font=SERIF, bg=False)

# LLM Agent box
rbox(0.055, 0.75, 0.24, 0.16, C["lavend"], "#6B5494", 0.9)
txt(0.175, 0.855, "LLM Agent", fs=7, c="#4A3E63", w="bold", font=SERIF)
txt(0.175, 0.795, "wrong relation\ntype drift…", fs=5.5, c="#6B5494")

# Outcome reward (red ✗)
rbox(0.40, 0.80, 0.53, 0.10, "#F3E9EC", C["red"], 0.8)
txt(0.665, 0.880, "Outcome Reward  ✗", fs=6.5, c=C["red"], w="bold", font=SERIF)
txt(0.665, 0.822, "arrives only at the final answer", fs=5.5, c=C["grey"])

# Text PRM (red ✗)
rbox(0.40, 0.62, 0.53, 0.10, "#F3E9EC", C["red"], 0.8)
txt(0.665, 0.700, "Text-LLM PRM  ✗", fs=6.5, c=C["red"], w="bold", font=SERIF)
txt(0.665, 0.642, "verifier cannot compute structure", fs=5.5, c=C["grey"])

# Arrows from agent to reward boxes
arr(0.30, 0.85, 0.385, 0.86, C["grey"], 1.0, ls="--")
arr(0.30, 0.79, 0.385, 0.67, C["grey"], 1.0, ls="--")

# Gap label
txt(0.5, 0.565, "gap: nobody checks the graph", fs=6, c=C["red"], w="bold", font=SERIF)

# ============ (b) HG-PRM: Graph-Native ============
rbox(0.02, 0.025, 0.96, 0.475, C["bg_b"], C["green"], 1.2)
txt(0.5, 0.478, "(b) HG-PRM: Graph-Native Verification",
    fs=7.5, c=C["green"], w="bold", font=SERIF, bg=False)

# Agent
rbox(0.055, 0.30, 0.22, 0.14, C["lavend"], "#6B5494", 0.9)
txt(0.165, 0.395, "LLM Agent", fs=7, c="#4A3E63", w="bold", font=SERIF)
txt(0.165, 0.340, "proposes K=4\n+ pool", fs=5.5, c="#6B5494")

# Verifier box (green)
rbox(0.36, 0.24, 0.58, 0.20, C["pistach"], C["green"], 0.9)
txt(0.65, 0.410, "Graph-Native Verifier", fs=7, c=C["green"], w="bold", font=SERIF)
txt(0.65, 0.352, "C1 schema · C2 program mask · C3 type-reach",
    fs=5.5, c=C["green"])
txt(0.65, 0.290, "closed-form on (G, Σ) — exact, unhackable",
    fs=5.5, c=C["green"], font=SANS)

# Arrows agent→verifier→agent
arr(0.285, 0.37, 0.345, 0.36, C["grey"], 1.2)
arr(0.345, 0.31, 0.285, 0.32, C["green"], 1.2, ls="--")
txt(0.315, 0.250, "mask /\nscore", fs=5, c=C["green"])

# Output: dense reward
arr(0.65, 0.235, 0.65, 0.185, C["grey"], 1.2)
rbox(0.36, 0.075, 0.58, 0.10, C["lemon"], "#8F7020", 0.8)
txt(0.65, 0.150, "Dense Process Reward f", fs=7, c="#6E5410", w="bold", font=SERIF)
txt(0.65, 0.095, "test-time beam search · GRPO / DPO training",
    fs=5.5, c="#6E5410")

# Mask example (left bottom)
rbox(0.055, 0.065, 0.24, 0.20, "#F6FBF7", C["green"], 0.6)
txt(0.175, 0.235, "mask in action", fs=6, c=C["green"], w="bold", font=SERIF)
txt(0.175, 0.160, "step: issue_in\n(− affects ✗\n(− location_of ✗\n(+ issue_in ✓",
    fs=5.5, c=C["green"])
arr(0.30, 0.165, 0.35, 0.14, C["green"], 0.8, ls=":")

fig.savefig("/mnt/ssd/ynj/pro3/paper/figures/fig_motivation.pdf",
            bbox_inches="tight", dpi=300, facecolor="white")
plt.close()
print("fig_motivation.pdf saved")
