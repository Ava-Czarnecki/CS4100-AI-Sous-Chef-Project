"""Make report figures from results/*.csv.   Requires matplotlib (pip install matplotlib).

    python plot_results.py   ->  results/fig_policies.png, results/fig_learning_curves.png
"""
import csv
import glob
import os
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"random": "#9aa0a6", "fixed-priority": "#e69f00", "greedy": "#0072b2", "q-learning": "#009e73"}
LEVEL_ORDER = ["easy", "medium", "rush", "hard"]


def read_results():
    data = defaultdict(lambda: defaultdict(list))
    with open("results/results.csv") as f:
        for r in csv.DictReader(f):
            data[r["level"]][r["policy"]].append(float(r["reward"]))
    return data


def fig_policies(data):
    levels = [l for l in LEVEL_ORDER if l in data]
    pols = ["random", "fixed-priority", "greedy", "q-learning"]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.2
    for j, p in enumerate(pols):
        means = [st.mean(data[l][p]) for l in levels]
        cis = [1.96 * st.stdev(data[l][p]) / len(data[l][p]) ** 0.5 for l in levels]
        ax.bar([i + (j - 1.5) * w for i in range(len(levels))], means, w, yerr=cis,
               capsize=2, label=p, color=COL[p])
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels)
    ax.set_ylabel("mean total reward per episode (± 95% CI)")
    ax.set_title("Policy comparison on held-out episodes")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/fig_policies.png", dpi=160)


def fig_curves(data, window=500):
    files = {os.path.basename(p)[8:-4]: p for p in glob.glob("results/q_curve_*.csv")}
    levels = [l for l in LEVELS_PRESENT(files)]
    fig, axes = plt.subplots(1, len(levels), figsize=(3.6 * len(levels), 3.2), sharex=True)
    if len(levels) == 1:
        axes = [axes]
    for ax, l in zip(axes, levels):
        with open(files[l]) as f:
            ys = [float(r["reward"]) for r in csv.DictReader(f)]
        ma = [sum(ys[i - window:i]) / window for i in range(window, len(ys) + 1)]
        ax.plot(range(window, len(ys) + 1), ma, color=COL["q-learning"], label="Q-learning (training)")
        if l in data:
            ax.axhline(st.mean(data[l]["greedy"]), color=COL["greedy"], ls="--", label="greedy")
            ax.axhline(st.mean(data[l]["fixed-priority"]), color=COL["fixed-priority"], ls=":", label="fixed-priority")
        ax.set_title(l)
        ax.set_xlabel("training episode")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"reward ({window}-episode moving avg)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig("results/fig_learning_curves.png", dpi=160)


def LEVELS_PRESENT(files):
    return [l for l in LEVEL_ORDER if l in files]


if __name__ == "__main__":
    d = read_results()
    fig_policies(d)
    fig_curves(d)
    print("wrote results/fig_policies.png and results/fig_learning_curves.png")
