"""Live recommender: reads the JSON snapshot written by the SousChefDump mod and prints a
recommended next action (greedy policy by default).

    python integration/live_recommender.py                      # watch the real game file
    python integration/live_recommender.py --file sample_state.json --once
    python integration/live_recommender.py --stage-map integration/stage_map.json

HONEST LIMITATION: the mod only exposes (a) every entity with a CPatience (customer groups) with its
phase and remaining patience, and (b) histograms of item IDs / appliance IDs. It does NOT know which
dish belongs to which customer or how far each dish is along its recipe. The simulator's stage
(RAW/PREPPED/COOKING/READY) is therefore approximated:
  * groups in phase `awaiting_food`, most urgent first, are paired with dishes that are READY
    (item IDs listed under "ready_item_ids" in the stage map); the rest are treated as RAW.
  * clean/dirty plate counts come from "clean_plate_ids" / "dirty_plate_ids".
Those ID lists are unknown until you look at the "items" histogram while playing (see INTEGRATION.md).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sous_chef.env import (ACTION_NAMES, RAW, READY, Config, KitchenEnv,  # noqa: E402
                           Order)
from sous_chef.policies import GreedyPolicy  # noqa: E402

DEFAULT_FILE = os.path.expandvars(
    r"%USERPROFILE%\AppData\LocalLow\It's Happening\PlateUp\sous_chef_state.json")


def load_stage_map(path):
    base = {"ready_item_ids": [], "clean_plate_ids": [], "dirty_plate_ids": [],
            "oven_appliance_ids": [], "n_ovens": 2}
    if path and os.path.exists(path):
        with open(path) as f:
            base.update(json.load(f))
    return base


def snapshot_to_env(snap, smap):
    """Build a KitchenEnv in the state implied by a game snapshot (approximate, see module doc)."""
    cfg = Config(arrival_prob=0.0, n_ovens=smap["n_ovens"])
    env = KitchenEnv(cfg, seed=0)
    waiting = [p for p in snap.get("patience", [])
               if p["phase"] == "awaiting_food" and p["active"] and p["start"] > 0]
    waiting.sort(key=lambda p: p["remaining"])                 # most urgent first
    items = {int(k): v for k, v in snap.get("items", {}).items()}
    n_ready = sum(items.get(i, 0) for i in smap["ready_item_ids"])
    env.clean = sum(items.get(i, 0) for i in smap["clean_plate_ids"])
    env.dirty = sum(items.get(i, 0) for i in smap["dirty_plate_ids"])
    env.orders = []
    for k, p in enumerate(waiting):
        stage = READY if k < n_ready else RAW
        env.orders.append(Order(stage, max(p["remaining"], 0.0), max(p["start"], 1e-6), 0))
    return env


def recommend(snap, smap, policy):
    env = snapshot_to_env(snap, smap)
    a = policy.act(env)
    o = env.target_order(a)
    detail = f" (most urgent customer has {o.patience:.0f}s left)" if o else ""
    return f"Recommend: {ACTION_NAMES[a]}{detail}", env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--stage-map", default=os.path.join(os.path.dirname(__file__), "stage_map.json"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    smap, policy, last = load_stage_map(a.stage_map), GreedyPolicy(), None
    while True:
        try:
            with open(a.file) as f:
                snap = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            snap = None
        if snap and snap.get("t") != last:
            last = snap["t"]
            msg, env = recommend(snap, smap, policy)
            print(f"[t={snap['t']:8.1f}] {env.describe()}\n            {msg}", flush=True)
        elif snap is None and a.once:
            sys.exit(f"no snapshot at {a.file}")
        if a.once:
            break
        time.sleep(0.25)


if __name__ == "__main__":
    main()
