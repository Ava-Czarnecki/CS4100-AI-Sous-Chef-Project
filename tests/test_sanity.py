"""Sanity-check scenarios where the correct answer is obvious.

Run:  python -m unittest discover -s tests -v   (from the project root)
"""
import unittest

from sous_chef.env import (COOK, PREP, PREPPED, RAW, READY, SERVE, WASH, Config,
                           KitchenEnv, Order)
from sous_chef.policies import GreedyPolicy


def make_env(orders, clean=2, dirty=0):
    cfg = Config(arrival_prob=0.0)       # no random arrivals -> deterministic
    env = KitchenEnv(cfg, seed=0)
    env.orders = orders
    env.clean, env.dirty = clean, dirty
    return env


class StateFeatureTests(unittest.TestCase):
    """The three Q-learning state designs must be hashable and keep the state space small."""

    def _env(self, mode, orders, **kw):
        env = KitchenEnv(Config(arrival_prob=0.0, state_mode=mode, **kw), seed=0)
        env.orders = orders
        return env

    def test_rich_counts_separates_one_vs_two_prepped_dishes(self):
        one = [Order(PREPPED, 30, 40, 0)]
        two = [Order(PREPPED, 30, 40, 0), Order(PREPPED, 35, 40, 0)]
        self.assertNotEqual(self._env("rich_counts", one).observe(), self._env("rich_counts", two).observe())
        # plain "rich" only sees the urgency of the most urgent prepped order, so it cannot tell these apart
        self.assertEqual(self._env("rich", one).observe(), self._env("rich", two).observe())

    def test_rich_already_sees_oven_blocked_by_ready_dish(self):
        # a ready dish occupies an oven, so "ovens_free" already reveals it (found while testing the new feature)
        free = self._env("rich", []).observe()
        blocked = self._env("rich", [Order(READY, 30, 40, 0), Order(READY, 35, 40, 0)]).observe()
        self.assertEqual(free[-1] - blocked[-1], 2)

    def test_state_counts_are_capped(self):
        many = [Order(RAW, 30, 40, 0) for _ in range(4)]
        s = self._env("rich_counts", many).observe()
        self.assertTrue(all(0 <= x <= 3 for x in s))     # every feature is a small integer

    def test_all_modes_hashable(self):
        for mode in ("coarse", "rich", "rich_counts"):
            hash(self._env(mode, [Order(PREPPED, 10, 40, 0)]).observe())


class SanityTests(unittest.TestCase):
    def test_serve_ready_order_when_critical(self):
        env = make_env([Order(READY, 3, 40, 0), Order(RAW, 40, 40, 0)])
        self.assertEqual(GreedyPolicy().act(env), SERVE)

    def test_prep_when_only_raw(self):
        env = make_env([Order(RAW, 30, 40, 0)])
        self.assertEqual(GreedyPolicy().act(env), PREP)

    def test_cook_when_prepped_and_oven_free(self):
        env = make_env([Order(PREPPED, 30, 40, 0)])
        self.assertEqual(GreedyPolicy().act(env), COOK)

    def test_wash_when_ready_but_no_clean_plate(self):
        env = make_env([Order(READY, 20, 40, 0)], clean=0, dirty=1)
        self.assertEqual(GreedyPolicy().act(env), WASH)

    def test_serve_requires_clean_plate(self):
        env = make_env([Order(READY, 20, 40, 0)], clean=0, dirty=0)
        self.assertNotIn(SERVE, env.valid_actions())

    def test_serving_gives_reward_and_dirty_plate(self):
        env = make_env([Order(READY, 30, 40, 0)])
        _, r, _, _ = env.step(SERVE)
        self.assertEqual(env.metrics.served, 1)
        self.assertEqual(env.dirty, 1)
        self.assertGreater(r, 5)

    def test_customer_abandons_when_ignored(self):
        env = make_env([Order(RAW, 2, 40, 0)])
        for _ in range(3):
            env.step(4)  # WAIT
        self.assertEqual(env.metrics.abandoned, 1)

    def test_target_is_most_urgent(self):
        env = make_env([Order(RAW, 30, 40, 0), Order(RAW, 8, 40, 0)])
        self.assertEqual(env.target_order(PREP).patience, 8)

    def test_episode_terminates(self):
        env = KitchenEnv(Config(), seed=1)
        done, n = False, 0
        while not done:
            _, _, done, _ = env.step(GreedyPolicy().act(env))
            n += 1
            self.assertLess(n, 1000)


if __name__ == "__main__":
    unittest.main()
