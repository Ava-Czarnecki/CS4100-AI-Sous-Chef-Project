"""Ablation: how do state abstraction and learning-rate schedule affect Q-learning?

    python run_ablation.py [--episodes 30000] [--eval 300] [--seeds 3]

Writes results/ablation.csv. Greedy is included as the reference.
"""
import argparse
import csv
import dataclasses
import os

from sous_chef.env import Config
from sous_chef.policies import GreedyPolicy
from sous_chef.runner import evaluate, summarise, train_q

LEVELS = {"medium": Config(arrival_prob=0.14),
          "rush": Config(arrival_prob=0.22, patience_range=(25, 40))}
VARIANTS = {
    "coarse/const-alpha": dict(state_mode="coarse", decay_alpha=False),
    "coarse/decay-alpha": dict(state_mode="coarse", decay_alpha=True),
    "rich/const-alpha":   dict(state_mode="rich", decay_alpha=False),
    "rich/decay-alpha":   dict(state_mode="rich", decay_alpha=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3, help="independent training runs")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    out = []
    eval_seeds = list(range(a.eval))
    for lvl, base in LEVELS.items():
        g = summarise(evaluate(GreedyPolicy(), base, eval_seeds))["reward"]
        print(f"\n== {lvl} ==  greedy reference reward {g[0]:.1f}")
        out.append(dict(level=lvl, variant="greedy", train_seed=-1, reward=g[0], states=0))
        for name, v in VARIANTS.items():
            cfg = dataclasses.replace(base, state_mode=v["state_mode"])
            rs = []
            for ts in range(a.seeds):
                q, _ = train_q(cfg, episodes=a.episodes, seed=ts, log_every=0,
                               decay_alpha=v["decay_alpha"])
                r = summarise(evaluate(q, cfg, eval_seeds))["reward"][0]
                rs.append(r)
                out.append(dict(level=lvl, variant=name, train_seed=ts, reward=r,
                                states=len(q.Q)))
            print(f"  {name:<20} reward per training seed: "
                  f"{', '.join(f'{x:6.1f}' for x in rs)}  mean {sum(rs)/len(rs):6.1f}")
    with open("results/ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
