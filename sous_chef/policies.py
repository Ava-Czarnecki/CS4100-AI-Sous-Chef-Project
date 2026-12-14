"""Decision policies: Random, FixedPriority, Greedy (proposal baseline), Q-learning."""
from __future__ import annotations

import pickle
import random
from collections import defaultdict

from .env import (COOK, N_ACTIONS, PREP, SERVE, WAIT, WASH, ACTION_NAMES,
                  KitchenEnv)


class Policy:
    name = "policy"

    def act(self, env: KitchenEnv) -> int:
        raise NotImplementedError


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, env):
        acts = env.valid_actions()
        non_wait = [a for a in acts if a != WAIT]
        return self.rng.choice(non_wait or acts)


class FixedPriorityPolicy(Policy):
    """Naive static rule: always SERVE > COOK > PREP > WASH, ignoring urgency."""
    name = "fixed-priority"
    ORDER = [SERVE, COOK, PREP, WASH]

    def act(self, env):
        valid = env.valid_actions()
        for a in self.ORDER:
            if a in valid:
                return a
        return WAIT


class GreedyPolicy(Policy):
    """Proposal baseline: score every valid task and recommend the best.

    score = stage_weight + urgency_weight * urgency(target order) + resource bonus
    urgency = 1 - patience/max_patience  (0 = fresh, 1 = about to leave)
    """
    name = "greedy"

    def __init__(self, w_serve=3.0, w_cook=2.0, w_prep=1.0, w_wash=0.5,
                 w_urgency=4.0, w_wash_blocked=3.0):
        self.w = dict(serve=w_serve, cook=w_cook, prep=w_prep, wash=w_wash,
                      urg=w_urgency, wash_blocked=w_wash_blocked)

    def scores(self, env: KitchenEnv) -> dict[int, float]:
        w = self.w
        out = {}
        for a in env.valid_actions():
            if a == WAIT:
                out[a] = -1.0
                continue
            if a == WASH:
                s = w["wash"]
                # washing matters if a dish is ready/cooking but no clean plate
                if env.clean == 0 and any(o.stage >= 2 for o in env.orders):
                    s += w["wash_blocked"]
                out[a] = s
                continue
            o = env.target_order(a)
            urg = 1.0 - max(o.patience, 0) / o.max_patience
            base = {SERVE: w["serve"], COOK: w["cook"], PREP: w["prep"]}[a]
            out[a] = base + w["urg"] * urg
        return out

    def act(self, env):
        sc = self.scores(env)
        return max(sc, key=sc.get)


class QLearningPolicy(Policy):
    """Tabular Q-learning over the discretised kitchen state (semi-MDP discount)."""
    name = "q-learning"

    def __init__(self, alpha=0.1, gamma=0.97, eps_start=1.0, eps_end=0.05,
                 seed=0, decay_alpha=False, alpha_min=0.01):
        self.Q = defaultdict(lambda: [0.0] * N_ACTIONS)
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end = eps_start, eps_end
        self.rng = random.Random(seed)
        self.eps = eps_start
        self.training = False
        self.decay_alpha, self.alpha_min = decay_alpha, alpha_min
        self.visits = defaultdict(int)

    def _best(self, s, valid):
        q = self.Q[s]
        best = max(q[a] for a in valid)
        return self.rng.choice([a for a in valid if q[a] == best])

    def act(self, env):
        valid = env.valid_actions()
        s = env.observe()
        if self.training and self.rng.random() < self.eps:
            return self.rng.choice(valid)
        return self._best(s, valid)

    def update(self, s, a, r, s2, valid2, done, duration):
        q = self.Q[s]
        target = r
        if not done:
            target += (self.gamma ** duration) * max(self.Q[s2][a2] for a2 in valid2)
        alpha = self.alpha
        if self.decay_alpha:
            self.visits[(s, a)] += 1
            alpha = max(self.alpha_min, 1.0 / self.visits[(s, a)] ** 0.7)
        q[a] += alpha * (target - q[a])

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(dict(self.Q), f)

    def load(self, path):
        with open(path, "rb") as f:
            self.Q = defaultdict(lambda: [0.0] * N_ACTIONS, pickle.load(f))


def explain(env: KitchenEnv, policy: Policy) -> str:
    """Human-readable recommendation, as the in-game overlay would show it."""
    a = policy.act(env)
    o = env.target_order(a)
    extra = f" (customer patience {o.patience:.0f}/{o.max_patience:.0f})" if o else ""
    return f"Recommend: {ACTION_NAMES[a]}{extra}"
