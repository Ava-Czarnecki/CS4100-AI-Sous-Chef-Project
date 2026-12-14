"""Summaries, paired comparisons and figures for the final experiments.

    python analyze_final.py          (needs matplotlib for the figures; tables print without it)

Reads results/final/{baselines.csv,q_runs.csv,q_meta.csv,q_curves.json,tuned_greedy.json}
Writes results/final/summary.md, results/final/fig_final_policies.png, results/final/fig_final_curves.png

Model selection: for each level the Q-learning design (state x gamma) shown as "Q-learning (selected)" is the
one with the highest *training* reward over the last 5,000 training episodes, averaged over training seeds.
That uses only training seeds, never the held-out test seeds, so the headline comparison is not optimistic.
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict

OUT = os.path.join("results", "final")
LEVELS = ["easy", "medium", "rush", "hard"]
BASE = ["random", "fixed-priority", "greedy-default", "greedy-tuned"]


def ci95(xs):
    return 1.96 * st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0


def load():
    base = defaultdict(dict)                     # (level, policy) -> {seed: (reward, served, abandoned)}
    with open(os.path.join(OUT, "baselines.csv")) as f:
        for r in csv.DictReader(f):
            base[(r["level"], r["policy"])][int(r["seed"])] = (float(r["reward"]), float(r["served"]), float(r["abandoned"]))
    runs = defaultdict(dict)                     # (level, state, gamma, train_seed) -> {seed: (...)}
    with open(os.path.join(OUT, "q_runs.csv")) as f:
        for r in csv.DictReader(f):
            runs[(r["level"], r["state"], float(r["gamma"]), int(r["train_seed"]))][int(r["seed"])] = (
                float(r["reward"]), float(r["served"]), float(r["abandoned"]))
    meta = {}
    with open(os.path.join(OUT, "q_meta.csv")) as f:
        for r in csv.DictReader(f):
            meta[(r["level"], r["state"], float(r["gamma"]), int(r["train_seed"]))] = int(r["n_states"])
    with open(os.path.join(OUT, "q_curves.json")) as f:
        curves = {tuple(k.split("|")): v for k, v in json.load(f).items()}
    curves = {(l, s, float(g), int(t)): v for (l, s, g, t), v in curves.items()}
    with open(os.path.join(OUT, "tuned_greedy.json")) as f:
        tuned = json.load(f)
    return base, runs, meta, curves, tuned


def main():
    base, runs, meta, curves, tuned = load()
    designs = sorted({(s, g) for (_, s, g, _) in runs})
    n_seeds = len({t for (*_, t) in runs})
    md = []
    sel = {}

    # ---- table 1: baselines and selected Q-learning per level
    md.append("### Main comparison (mean total reward per episode, 300 held-out episodes)\n")
    md.append("| level | random | fixed-priority | greedy (hand-set) | greedy (tuned) | Q-learning (selected design) |")
    md.append("|---|---|---|---|---|---|")
    for lv in LEVELS:
        cells = []
        for p in BASE:
            v = [x[0] for x in base[(lv, p)].values()]
            cells.append(f"{st.mean(v):.1f} ± {ci95(v):.1f}")
        # select design by training reward (last 10 points of the 500-episode moving average = last 5,000 episodes)
        score = {d: st.mean(st.mean(curves[(lv, d[0], d[1], t)][-10:]) for t in range(n_seeds)) for d in designs}
        sel[lv] = max(score, key=score.get)
        per_seed = [st.mean(x[0] for x in runs[(lv, sel[lv][0], sel[lv][1], t)].values()) for t in range(n_seeds)]
        cells.append(f"{st.mean(per_seed):.1f} (min {min(per_seed):.1f}, max {max(per_seed):.1f}) [{sel[lv][0]}, γ={sel[lv][1]}]")
        md.append(f"| {lv} | " + " | ".join(cells) + " |")
    md.append(f"\n*Baselines: mean ± 95% CI over the 300 test episodes. Q-learning: mean over {n_seeds} independent training runs, "
              "each evaluated on the same 300 test episodes; the design in brackets was chosen by training reward only.*\n")

    # ---- table 2: paired differences, selected design vs tuned greedy and vs fixed priority
    md.append("### Paired differences on identical test episodes (mean over training runs; spread across runs)\n")
    md.append("| level | greedy (tuned) − greedy (hand-set) | greedy (tuned) − fixed-priority | Q-learning (selected) − greedy (tuned) | training runs with Q > tuned greedy | Q-learning (selected) − fixed-priority | training runs with Q > fixed-priority |")
    md.append("|---|---|---|---|---|---|---|")
    for lv in LEVELS:
        seeds = sorted(base[(lv, "greedy-tuned")])
        def mdiff(a, b):
            return [a[s][0] - b[s][0] for s in seeds]
        gt, gd, fx = base[(lv, "greedy-tuned")], base[(lv, "greedy-default")], base[(lv, "fixed-priority")]
        d1, d2 = mdiff(gt, gd), mdiff(gt, fx)
        qd, qf = [], []
        for t in range(n_seeds):
            q = runs[(lv, sel[lv][0], sel[lv][1], t)]
            qd.append(st.mean(q[s][0] - gt[s][0] for s in seeds))
            qf.append(st.mean(q[s][0] - fx[s][0] for s in seeds))
        wins = sum(1 for x in qd if x > 0)
        winsf = sum(1 for x in qf if x > 0)
        md.append(f"| {lv} | {st.mean(d1):+.2f} ± {ci95(d1):.2f} | {st.mean(d2):+.2f} ± {ci95(d2):.2f} | "
                  f"{st.mean(qd):+.2f} (runs: {', '.join(f'{x:+.1f}' for x in qd)}) | {wins}/{n_seeds} | "
                  f"{st.mean(qf):+.2f} (runs: {', '.join(f'{x:+.1f}' for x in qf)}) | {winsf}/{n_seeds} |")

    # ---- table 3: every design
    md.append("\n### All Q-learning designs (mean eval reward over training runs; min–max; mean |Q| = states visited)\n")
    md.append("| level | design (state, γ) | reward | min–max over runs | served | abandoned | mean |Q| |")
    md.append("|---|---|---|---|---|---|---|")
    for lv in LEVELS:
        for d in designs:
            ps = [st.mean(x[0] for x in runs[(lv, d[0], d[1], t)].values()) for t in range(n_seeds)]
            sv = st.mean(st.mean(x[1] for x in runs[(lv, d[0], d[1], t)].values()) for t in range(n_seeds))
            ab = st.mean(st.mean(x[2] for x in runs[(lv, d[0], d[1], t)].values()) for t in range(n_seeds))
            nq = st.mean(meta[(lv, d[0], d[1], t)] for t in range(n_seeds))
            md.append(f"| {lv} | {d[0]}, {d[1]} | {st.mean(ps):.1f} | {min(ps):.1f} – {max(ps):.1f} | {sv:.1f} | {ab:.1f} | {nq:.0f} |")

    # ---- table 4: tuned greedy weights
    md.append("\n### Tuned greedy weights (random search on seeds disjoint from the test seeds)\n")
    md.append("| level | w_serve | w_cook | w_prep | w_wash | w_urgency | w_wash_blocked | tuning-seed reward (hand-set → tuned) |")
    md.append("|---|---|---|---|---|---|---|---|")
    md.append("| hand-set | 3.0 | 2.0 | 1.0 | 0.5 | 4.0 | 3.0 | n/a |")
    for lv in LEVELS:
        w = tuned[lv]["weights"]
        md.append(f"| {lv} | {w['w_serve']} | {w['w_cook']} | {w['w_prep']} | {w['w_wash']} | {w['w_urgency']} | {w['w_wash_blocked']} | "
                  f"{tuned[lv]['default_score']:.1f} → {tuned[lv]['tuned_score']:.1f} |")

    text = "\n".join(md)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)

    try:
        figures(base, runs, curves, designs, sel, n_seeds)
    except ImportError:
        print("\n(matplotlib not installed: figures skipped)")


def figures(base, runs, curves, designs, sel, n_seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"random": "#9aa0a6", "fixed-priority": "#e69f00", "greedy-default": "#56b4e9",
           "greedy-tuned": "#0072b2", "q": "#009e73"}
    fig, ax = plt.subplots(figsize=(9, 4))
    names = BASE + ["Q-learning (selected)"]
    w = 0.16
    for j, name in enumerate(names):
        means, errs = [], []
        for lv in LEVELS:
            if name in BASE:
                v = [x[0] for x in base[(lv, name)].values()]
                means.append(st.mean(v)); errs.append(ci95(v))
            else:
                ps = [st.mean(x[0] for x in runs[(lv, sel[lv][0], sel[lv][1], t)].values()) for t in range(n_seeds)]
                means.append(st.mean(ps)); errs.append(st.stdev(ps) if len(ps) > 1 else 0)
        ax.bar([i + (j - 2) * w for i in range(len(LEVELS))], means, w, yerr=errs, capsize=2,
               label=name, color=col.get(name, col["q"]))
    ax.set_xticks(range(len(LEVELS))); ax.set_xticklabels(LEVELS)
    ax.set_ylabel("mean total reward per episode")
    ax.set_title("Held-out comparison (error bars: 95% CI over episodes; Q-learning: s.d. over training runs)", fontsize=9)
    ax.legend(frameon=False, ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_final_policies.png"), dpi=160)

    scol = {"coarse": "#cc79a7", "rich": "#e69f00", "rich_counts": "#009e73"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.3))
    for ax, lv in zip(axes, LEVELS):
        for (s, g) in designs:
            ys = [sum(curves[(lv, s, g, t)][i] for t in range(n_seeds)) / n_seeds
                  for i in range(len(curves[(lv, s, g, 0)]))]
            ax.plot([500 * (i + 1) for i in range(len(ys))], ys, color=scol[s],
                    ls="-" if g < 0.99 else "--", lw=1.2, label=f"{s}, γ={g}")
        gt = st.mean(x[0] for x in base[(lv, "greedy-tuned")].values())
        ax.axhline(gt, color="#0072b2", ls=":", lw=1.5, label="greedy (tuned)")
        ax.set_title(lv); ax.set_xlabel("training episode")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("training reward\n(500-ep avg, mean of 5 runs)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_final_curves.png"), dpi=160)
    print("\nwrote figures")


if __name__ == "__main__":
    main()
