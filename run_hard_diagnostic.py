"""Diagnose Q-learning's collapse on the 'hard' level (1 oven, 1 plate): which design choice matters?
    python run_hard_diagnostic.py     -> results/hard_diagnostic.csv
"""
import csv, dataclasses
from sous_chef.env import Config
from sous_chef.policies import GreedyPolicy
from sous_chef.runner import evaluate, summarise, train_q

HARD = Config(arrival_prob=0.18, patience_range=(25, 40), n_ovens=1, start_clean_plates=1,
              cook_duration=10, wash_time=4)
seeds = list(range(200))
g = summarise(evaluate(GreedyPolicy(), HARD, seeds))["reward"][0]
print(f"greedy reference: {g:.1f}")
rows = []
for state in ("coarse", "rich"):
    for gamma in (0.97, 0.995):
        cfg = dataclasses.replace(HARD, state_mode=state)
        q, _ = train_q(cfg, episodes=30000, seed=0, log_every=0, decay_alpha=True, gamma=gamma)
        s = summarise(evaluate(q, cfg, seeds))
        print(f"state={state:<6} gamma={gamma}: reward {s['reward'][0]:8.1f}  served {s['served'][0]:5.2f}", flush=True)
        rows.append(dict(state=state, gamma=gamma, reward=s['reward'][0], served=s['served'][0]))
with open("results/hard_diagnostic.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
