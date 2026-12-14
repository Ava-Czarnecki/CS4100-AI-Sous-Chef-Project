"""Episode runner, Q-learning trainer and evaluation helpers."""
from __future__ import annotations

import math
import statistics as st

from .env import Config, KitchenEnv
from .policies import Policy, QLearningPolicy


def run_episode(policy: Policy, cfg: Config, seed: int):
    env = KitchenEnv(cfg, seed=seed)
    env.reset(seed)
    done = False
    while not done:
        a = policy.act(env)
        _, _, done, _ = env.step(a)
    return env.metrics


def train_q(cfg: Config, episodes=3000, seed=0, log_every=500, **kw):
    agent = QLearningPolicy(seed=seed, **kw)
    agent.training = True
    env = KitchenEnv(cfg)
    curve = []
    for ep in range(episodes):
        agent.eps = max(agent.eps_end,
                        agent.eps_start * (1 - ep / (0.8 * episodes)))
        # training seeds are disjoint from evaluation seeds (>= 10_000)
        s = env.reset(10_000 + seed * 1_000_000 + ep)
        done = False
        while not done:
            a = agent.act(env)
            s2, r, done, info = env.step(a)
            agent.update(s, a, r, s2, env.valid_actions(), done, info["duration"])
            s = s2
        curve.append(env.metrics.total_reward)
        if log_every and (ep + 1) % log_every == 0:
            recent = curve[-log_every:]
            print(f"  [q-learning] ep {ep+1:5d}  avg reward (last {log_every}) "
                  f"= {sum(recent)/len(recent):7.1f}  eps={agent.eps:.2f}  "
                  f"|Q|={len(agent.Q)}")
    agent.training = False
    return agent, curve


def evaluate(policy: Policy, cfg: Config, seeds):
    rows = []
    for sd in seeds:
        m = run_episode(policy, cfg, sd)
        rows.append(dict(seed=sd, reward=m.total_reward, served=m.served,
                         abandoned=m.abandoned, avg_ct=m.avg_completion_time,
                         patience_left=m.avg_patience_left, idle=m.idle_ticks))
    return rows


def _mean_ci(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    ci = 1.96 * st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return m, ci


def summarise(rows):
    out = {}
    for k in ("reward", "served", "abandoned", "avg_ct", "patience_left", "idle"):
        out[k] = _mean_ci([r[k] for r in rows])
    return out
