"""Compare Random / Fixed-priority / Greedy / Q-learning on the kitchen simulator.

    python run_experiments.py                # default: 3 difficulty levels
    python run_experiments.py --episodes 5000 --eval 300

Writes results/results.csv and results/q_curve_<level>.csv.
All policies are evaluated on the SAME held-out seeds (paired comparison).
"""
import argparse
import csv
import dataclasses
import os

from sous_chef.env import Config
from sous_chef.policies import FixedPriorityPolicy, GreedyPolicy, RandomPolicy
from sous_chef.runner import evaluate, summarise, train_q

LEVELS = {
    "easy":   Config(arrival_prob=0.08),
    "medium": Config(arrival_prob=0.14),
    "rush":   Config(arrival_prob=0.22, patience_range=(25, 40)),
    # constrained kitchen: 1 oven, 1 starting plate, slower cooking/washing -> resource juggling matters
    "hard":   Config(arrival_prob=0.18, patience_range=(25, 40), n_ovens=1,
                     start_clean_plates=1, cook_duration=10, wash_time=4),
}


def paired(rows_a, rows_b, key="reward"):
    """Mean paired difference (a - b) over identical seeds, with 95% CI and z-statistic."""
    d = [x[key] - y[key] for x, y in zip(rows_a, rows_b)]
    n = len(d)
    m = sum(d) / n
    sd = (sum((v - m) ** 2 for v in d) / (n - 1)) ** 0.5
    se = sd / n ** 0.5
    return m, 1.96 * se, (m / se if se > 0 else float("inf"))


def fmt(ms):
    m, ci = ms
    return f"{m:7.2f}±{ci:4.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000, help="Q-learning training episodes")
    ap.add_argument("--eval", type=int, default=200, help="evaluation episodes per policy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)
    eval_seeds = list(range(args.eval))          # held out: training uses seeds >= 10_000
    all_rows = []

    for level, cfg in LEVELS.items():
        print(f"\n=== level: {level} (arrival_prob={cfg.arrival_prob}) ===")
        print("training Q-learning ...")
        # best design from run_ablation.py: rich state + decaying learning rate
        cfg = dataclasses.replace(cfg, state_mode="rich")
        q, curve = train_q(cfg, episodes=args.episodes, seed=args.seed, decay_alpha=True)
        with open(f"results/q_curve_{level}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["episode", "reward"])
            w.writerows(enumerate(curve))

        policies = [RandomPolicy(args.seed), FixedPriorityPolicy(), GreedyPolicy(), q]
        print(f"\n{'policy':<15}{'reward':>14}{'served':>14}{'abandoned':>14}"
              f"{'avg_ct':>14}{'patience_left':>15}")
        by_policy = {}
        for p in policies:
            rows = evaluate(p, cfg, eval_seeds)
            by_policy[p.name] = rows
            s = summarise(rows)
            print(f"{p.name:<15}{fmt(s['reward']):>14}{fmt(s['served']):>14}"
                  f"{fmt(s['abandoned']):>14}{fmt(s['avg_ct']):>14}"
                  f"{fmt(s['patience_left']):>15}")
            for r in rows:
                all_rows.append(dict(level=level, policy=p.name, **r))

        print("\npaired reward differences (same seeds; mean diff ± 95% CI, z):")
        for a_, b_ in [("greedy", "fixed-priority"), ("q-learning", "greedy"),
                       ("q-learning", "fixed-priority")]:
            m, ci, z = paired(by_policy[a_], by_policy[b_])
            print(f"  {a_:>11} - {b_:<14} {m:+7.2f} ± {ci:5.2f}   z = {z:+5.1f}")
        q.save(f"results/q_table_{level}.pkl")

    with open("results/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print("\nwrote results/results.csv")


if __name__ == "__main__":
    main()
