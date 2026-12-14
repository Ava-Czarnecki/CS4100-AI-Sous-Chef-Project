"""Final experiments for the draft report.

    python run_final_experiments.py tune          # tune greedy weights (seeds disjoint from test seeds)
    python run_final_experiments.py q             # Q-learning: 3 state designs x 2 gammas x N training seeds
    python run_final_experiments.py all           # both, then the baselines
    options: --episodes 30000 --seeds 5 --eval 300 --workers 12

Everything is written to results/final/. All policies are evaluated on the SAME held-out test seeds
(0 .. eval-1). Greedy tuning uses seeds >= 9,000,000 and Q-learning training uses seeds >= 10,000 +
train_seed * 1,000,000, so no policy ever sees a test seed while it is being tuned or trained.
"""
import argparse
import csv
import dataclasses
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from run_experiments import LEVELS
from sous_chef.policies import FixedPriorityPolicy, GreedyPolicy, RandomPolicy
from sous_chef.runner import run_episode, train_q

OUT = os.path.join("results", "final")
STATES = ["coarse", "rich", "rich_counts"]
GAMMAS = [0.97, 0.995]
WEIGHT_RANGES = dict(w_serve=(0, 6), w_cook=(0, 6), w_prep=(0, 6), w_wash=(0, 4),
                     w_urgency=(0, 10), w_wash_blocked=(0, 8))
TUNE_SEEDS_A = range(9_000_000, 9_000_060)      # stage 1: cheap screening
TUNE_SEEDS_B = range(9_100_000, 9_100_300)      # stage 2: re-evaluate the best few


# ---------------------------------------------------------------- workers (top level => picklable)
def _mean_reward(args):
    level, weights, seeds = args
    pol = GreedyPolicy(**weights)
    cfg = LEVELS[level]
    seeds = list(seeds)
    return sum(run_episode(pol, cfg, s).total_reward for s in seeds) / len(seeds)


def _eval_policy(policy, cfg, seeds):
    rows = []
    for s in seeds:
        m = run_episode(policy, cfg, s)
        rows.append((s, m.total_reward, m.served, m.abandoned))
    return rows


def _q_job(args):
    level, state, gamma, train_seed, episodes, n_eval = args
    cfg = dataclasses.replace(LEVELS[level], state_mode=state)
    agent, curve = train_q(cfg, episodes=episodes, seed=train_seed, log_every=0,
                           decay_alpha=True, gamma=gamma)
    ma = [sum(curve[i - 500:i]) / 500 for i in range(500, len(curve) + 1, 500)]
    rows = _eval_policy(agent, cfg, range(n_eval))
    return dict(level=level, state=state, gamma=gamma, train_seed=train_seed,
                n_states=len(agent.Q), rows=rows, curve=ma)


# ---------------------------------------------------------------- stages
def tune(args):
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(0)
    default = dict(w_serve=3.0, w_cook=2.0, w_prep=1.0, w_wash=0.5, w_urgency=4.0, w_wash_blocked=3.0)
    cands = [default] + [{k: round(rng.uniform(*r), 2) for k, r in WEIGHT_RANGES.items()}
                         for _ in range(args.candidates - 1)]
    result = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for level in LEVELS:
            t0 = time.time()
            scores = list(ex.map(_mean_reward, [(level, c, TUNE_SEEDS_A) for c in cands], chunksize=4))
            top = sorted(range(len(cands)), key=lambda i: -scores[i])[:8]
            if 0 not in top:
                top.append(0)                                    # always re-score the hand-set default
            fin = list(ex.map(_mean_reward, [(level, cands[i], TUNE_SEEDS_B) for i in top]))
            best_i = top[max(range(len(top)), key=lambda j: fin[j])]
            default_score = fin[top.index(0)]
            result[level] = dict(weights=cands[best_i], tuned_score=max(fin),
                                 default_weights=default, default_score=default_score)
            print(f"[tune] {level:7s} default {default_score:7.1f} -> tuned {max(fin):7.1f}  "
                  f"{cands[best_i]}  ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(OUT, "tuned_greedy.json"), "w") as f:
        json.dump(result, f, indent=2)


def baselines(args):
    with open(os.path.join(OUT, "tuned_greedy.json")) as f:
        tuned = json.load(f)
    rows = []
    for level, cfg in LEVELS.items():
        pols = {"random": RandomPolicy(0), "fixed-priority": FixedPriorityPolicy(),
                "greedy-default": GreedyPolicy(),
                "greedy-tuned": GreedyPolicy(**tuned[level]["weights"])}
        for name, pol in pols.items():
            for s, r, sv, ab in _eval_policy(pol, cfg, range(args.eval)):
                rows.append(dict(level=level, policy=name, seed=s, reward=r, served=sv, abandoned=ab))
    with open(os.path.join(OUT, "baselines.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("[baselines] wrote baselines.csv", flush=True)


def q_runs(args):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(lv, st, g, ts, args.episodes, args.eval)
            for lv in LEVELS for st in STATES for g in GAMMAS for ts in range(args.seeds)]
    rows, meta, curves, t0 = [], [], {}, time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(_q_job, jobs, chunksize=1), 1):
            key = f"{res['level']}|{res['state']}|{res['gamma']}|{res['train_seed']}"
            curves[key] = res["curve"]
            meta.append(dict(level=res["level"], state=res["state"], gamma=res["gamma"],
                             train_seed=res["train_seed"], n_states=res["n_states"]))
            for s, r, sv, ab in res["rows"]:
                rows.append(dict(level=res["level"], state=res["state"], gamma=res["gamma"],
                                 train_seed=res["train_seed"], seed=s, reward=r, served=sv, abandoned=ab))
            mean = sum(r[1] for r in res["rows"]) / len(res["rows"])
            print(f"[q {i:3d}/{len(jobs)}] {key:32s} reward {mean:8.1f}  |Q|={res['n_states']:6d}  "
                  f"({time.time()-t0:.0f}s)", flush=True)
    for name, data in (("q_runs.csv", rows), ("q_meta.csv", meta)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    with open(os.path.join(OUT, "q_curves.json"), "w") as f:
        json.dump(curves, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "q", "baselines", "all"])
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--seeds", type=int, default=5, help="independent Q-learning training runs per cell")
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--candidates", type=int, default=200, help="random greedy-weight candidates per level")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage in ("tune", "all"):
        tune(args)
    if args.stage in ("baselines", "all"):
        baselines(args)
    if args.stage in ("q", "all"):
        q_runs(args)


if __name__ == "__main__":
    main()
