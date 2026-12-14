"""Simplified, fully observable kitchen simulator modelled on PlateUp!.

One chef, one decision at a time. Each decision is a *task type*; the target
order is always the most urgent eligible one (lowest remaining patience), so
the policy decides WHAT kind of work to do next, matching the proposal
("serve a completed order, prepare food, wash dishes").

Order pipeline:   RAW --PREP--> PREPPED --COOK--> COOKING --(auto)--> READY --SERVE--> done
Resources:        ovens (a dish occupies one from COOK until SERVE), clean plates.
Serving consumes a clean plate and produces a dirty one; WASH turns dirty -> clean.

Time is in abstract ticks. Actions take several ticks; the world (patience,
arrivals, cooking) advances during them, so this is a semi-MDP.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

# --- order stages ---------------------------------------------------------
RAW, PREPPED, COOKING, READY = 0, 1, 2, 3

# --- actions (task types) -------------------------------------------------
PREP, COOK, SERVE, WASH, WAIT = 0, 1, 2, 3, 4
ACTION_NAMES = ["PREP", "COOK", "SERVE", "WASH", "WAIT"]
N_ACTIONS = 5


@dataclass
class Config:
    episode_len: int = 300          # ticks per episode
    arrival_prob: float = 0.14      # P(new customer per tick)
    max_customers: int = 4          # customers present at once
    patience_range: tuple = (30, 50)
    prep_time: int = 3
    cook_start_time: int = 1        # chef time to load the oven
    cook_duration: int = 8          # oven time (runs unattended)
    serve_time: int = 2
    wash_time: int = 3
    n_ovens: int = 2
    start_clean_plates: int = 2
    # rewards
    r_serve: float = 10.0
    r_serve_patience_bonus: float = 5.0   # * remaining_patience / initial_patience
    r_abandon: float = -10.0
    r_progress: float = 0.5               # small shaping for PREP/COOK/WASH-when-needed
    r_step: float = -0.01
    state_mode: str = "coarse"           # "coarse" | "rich" | "rich_counts"


@dataclass
class Order:
    stage: int
    patience: float
    max_patience: float
    arrived: int
    cook_left: int = 0


@dataclass
class Metrics:
    served: int = 0
    abandoned: int = 0
    total_reward: float = 0.0
    completion_times: list = field(default_factory=list)
    patience_at_serve: list = field(default_factory=list)  # fraction remaining
    idle_ticks: int = 0

    @property
    def avg_completion_time(self) -> float:
        ct = self.completion_times
        return sum(ct) / len(ct) if ct else float("nan")

    @property
    def avg_patience_left(self) -> float:
        p = self.patience_at_serve
        return sum(p) / len(p) if p else float("nan")


class KitchenEnv:
    def __init__(self, cfg: Config | None = None, seed: int | None = None):
        self.cfg = cfg or Config()
        self.rng = random.Random(seed)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = random.Random(seed)
        c = self.cfg
        self.t = 0
        self.orders: list[Order] = []
        self.clean = c.start_clean_plates
        self.dirty = 0
        self.metrics = Metrics()
        return self.observe()

    # ------------------------------------------------------------------
    # Helpers
    def _ovens_used(self) -> int:
        return sum(1 for o in self.orders if o.stage in (COOKING, READY))

    def _target(self, stage: int) -> Order | None:
        cands = [o for o in self.orders if o.stage == stage]
        return min(cands, key=lambda o: o.patience) if cands else None

    def valid_actions(self) -> list[int]:
        acts = [WAIT]
        if self._target(RAW):
            acts.append(PREP)
        if self._target(PREPPED) and self._ovens_used() < self.cfg.n_ovens:
            acts.append(COOK)
        if self._target(READY) and self.clean > 0:
            acts.append(SERVE)
        if self.dirty > 0:
            acts.append(WASH)
        return acts

    def target_order(self, action: int) -> Order | None:
        """The order an action would act on (for policies / explanations)."""
        return {PREP: self._target(RAW), COOK: self._target(PREPPED),
                SERVE: self._target(READY)}.get(action)

    # ------------------------------------------------------------------
    @staticmethod
    def _bucket(o) -> int:
        """0 = no order, 1 = critical, 2 = medium, 3 = comfortable."""
        if o is None:
            return 0
        f = o.patience / o.max_patience
        return 1 if f < 0.25 else 2 if f < 0.55 else 3

    def observe(self) -> tuple:
        """Discretised state used by tabular Q-learning (also human-readable)."""
        cnt = [0, 0, 0, 0]
        for o in self.orders:
            cnt[o.stage] += 1
        if self.cfg.state_mode == "rich":
            # urgency of the order each task type would act on, plus resources
            return (self._bucket(self._target(RAW)), self._bucket(self._target(PREPPED)),
                    self._bucket(self._target(READY)), min(cnt[COOKING], 2),
                    min(cnt[RAW], 2), min(self.clean, 2), min(self.dirty, 2),
                    self.cfg.n_ovens - self._ovens_used())
        if self.cfg.state_mode == "rich_counts":
            # "rich" plus the number of prepped and ready dishes (each capped at 2), so the agent can
            # tell how many dishes are waiting for an oven or for a plate, not just the most urgent one
            return (self._bucket(self._target(RAW)), self._bucket(self._target(PREPPED)),
                    self._bucket(self._target(READY)), min(cnt[COOKING], 2),
                    min(cnt[RAW], 2), min(cnt[PREPPED], 2), min(cnt[READY], 2),
                    min(self.clean, 2), min(self.dirty, 2),
                    self.cfg.n_ovens - self._ovens_used())
        if self.orders:
            frac = min(o.patience / o.max_patience for o in self.orders)
            pb = 1 if frac < 0.25 else 2 if frac < 0.55 else 3
        else:
            pb = 0
        return (cnt[RAW], cnt[PREPPED], cnt[COOKING], cnt[READY],
                pb, min(self.clean, 2), min(self.dirty, 2),
                self.cfg.n_ovens - self._ovens_used())

    # ------------------------------------------------------------------
    def _tick(self) -> float:
        """Advance the world by one tick; return reward earned in this tick."""
        c = self.cfg
        r = c.r_step
        for o in list(self.orders):
            o.patience -= 1
            if o.stage == COOKING:
                o.cook_left -= 1
                if o.cook_left <= 0:
                    o.stage = READY
            if o.patience <= 0:
                self.orders.remove(o)
                self.metrics.abandoned += 1
                r += c.r_abandon
        if len(self.orders) < c.max_customers and self.rng.random() < c.arrival_prob:
            p = self.rng.uniform(*c.patience_range)
            self.orders.append(Order(RAW, p, p, self.t))
        self.t += 1
        return r

    def step(self, action: int):
        """Execute a task. Returns (state, reward, done, info{duration})."""
        c = self.cfg
        if action not in self.valid_actions():
            action = WAIT
        dur = 1
        reward = 0.0
        served_order: Order | None = None
        shaping = 0.0

        if action == PREP:
            o = self._target(RAW); o.stage = PREPPED; dur = c.prep_time
            shaping = c.r_progress
        elif action == COOK:
            o = self._target(PREPPED); o.stage = COOKING
            o.cook_left = c.cook_duration; dur = c.cook_start_time
            shaping = c.r_progress
        elif action == SERVE:
            served_order = self._target(READY); dur = c.serve_time
            self.clean -= 1
        elif action == WASH:
            dur = c.wash_time
            # reward washing only when it unblocks serving / is useful
            if self.clean == 0 or any(o.stage in (COOKING, READY) for o in self.orders):
                shaping = c.r_progress
        else:
            self.metrics.idle_ticks += 1

        for _ in range(dur):
            reward += self._tick()
            if self.t >= c.episode_len:
                break

        # effects that resolve at the end of the action
        if action == WASH:
            self.dirty -= 1; self.clean += 1
        if served_order is not None:
            if served_order in self.orders:        # customer might have left meanwhile
                self.orders.remove(served_order)
                frac = max(served_order.patience, 0) / served_order.max_patience
                reward += c.r_serve + c.r_serve_patience_bonus * frac
                self.dirty += 1
                self.metrics.served += 1
                self.metrics.completion_times.append(self.t - served_order.arrived)
                self.metrics.patience_at_serve.append(frac)
            else:                                    # wasted: plate returns unused
                self.clean += 1
        reward += shaping
        self.metrics.total_reward += reward
        done = self.t >= c.episode_len
        return self.observe(), reward, done, {"duration": dur, "action": action}

    # ------------------------------------------------------------------
    def describe(self) -> str:
        names = ["raw", "prepped", "cooking", "ready"]
        parts = [f"{names[o.stage]}(p={o.patience:.0f})" for o in self.orders]
        return (f"t={self.t} orders=[{', '.join(parts)}] clean={self.clean} "
                f"dirty={self.dirty} ovens_free={self.cfg.n_ovens - self._ovens_used()}")
