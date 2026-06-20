#!/usr/bin/env python3
"""Profile where time goes — separate actual combat from strategy probes."""
import json
import time

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.run import run_act1
from sts_agent.strategy.sim_agent import SimStrategyAgent
from sts_agent.strategy.base import BaseStrategyAgent
from sts_agent.tracing import setup_tracing

# Track combat calls and whether we're inside a strategy probe
import threading
_state = threading.local()

timing = {"pick_card": [], "shop": [], "pick_branch": [], "rest": []}
combat_actual = []   # combat calls NOT inside a strategy probe
combat_in_probe = []  # combat calls inside strategy probes

def _in_probe():
    return getattr(_state, "in_probe", False)

# --- Wrap strategy methods to set in_probe flag ---
def _make_wrapper(orig, key):
    def wrapper(self, *args, **kwargs):
        old = getattr(_state, "in_probe", False)
        _state.in_probe = True
        t0 = time.time()
        try:
            result = orig(self, *args, **kwargs)
        finally:
            _state.in_probe = old
            timing[key].append(time.time() - t0)
        return result
    return wrapper

SimStrategyAgent.pick_card = _make_wrapper(SimStrategyAgent.pick_card, "pick_card")
SimStrategyAgent.shop = _make_wrapper(SimStrategyAgent.shop, "shop")
SimStrategyAgent.pick_branch = _make_wrapper(SimStrategyAgent.pick_branch, "pick_branch")
BaseStrategyAgent.pick_rest_choice = _make_wrapper(BaseStrategyAgent.pick_rest_choice, "rest")

# --- Wrap MCTSPlanner.act to split actual vs probe ---
orig_act = MCTSPlanner.act
def timed_act(self, combat):
    t0 = time.time()
    result = orig_act(self, combat)
    elapsed = time.time() - t0
    if _in_probe():
        combat_in_probe.append(elapsed)
    else:
        combat_actual.append(elapsed)
    return result
MCTSPlanner.act = timed_act

setup_tracing(experiment_name="profile-timing2")

with open("data/static_potion_costs.json") as f:
    costs_data = json.load(f)
    costs = costs_data.get("static_costs", costs_data)

total_times = []
for seed in range(5):
    t0 = time.time()
    agent = SimStrategyAgent(
        max_encounters_to_sim=3, sim_nodes=500, sim_sims=50,
        timeout_seconds=60, seed=seed,
    )
    planner = MCTSPlanner(simulations=500, max_nodes=500, seed=seed)
    planner.static_potion_costs = costs
    try:
        result = run_act1(planner, seed=seed, strategy_agent=agent, use_map=True)
        print(f"  seed {seed}: victory={result.victory} floors={result.floors_cleared}")
    except Exception as e:
        print(f"  seed {seed}: ERROR {type(e).__name__}: {e}")
    total_times.append(time.time() - t0)

total_wall = sum(total_times)
actual_combat_total = sum(combat_actual)
probe_combat_total = sum(combat_in_probe)

print(f"\n=== TIME BREAKDOWN (5 seeds, total={total_wall:.1f}s) ===\n")
print(f"Actual combat (planner.act in run):")
print(f"  total={actual_combat_total:7.1f}s ({actual_combat_total/total_wall*100:5.1f}%)  calls={len(combat_actual)}  avg={actual_combat_total/max(len(combat_actual),1):.3f}s")
print()
print(f"Strategy decisions (wall time incl. their internal probes):")
strat_total = 0
for dt in ["shop", "pick_card", "pick_branch", "rest"]:
    times = timing[dt]
    if not times:
        print(f"  {dt:15s}  no calls")
        continue
    t = sum(times)
    strat_total += t
    print(f"  {dt:15s}  total={t:7.1f}s ({t/total_wall*100:5.1f}%)  calls={len(times):3d}  avg={t/len(times):.2f}s")
print(f"  {'TOTAL':15s}  total={strat_total:7.1f}s ({strat_total/total_wall*100:5.1f}%)")

overhead = total_wall - actual_combat_total - strat_total
print(f"\nOverhead/other: {overhead:.1f}s ({overhead/total_wall*100:.1f}%)")
print(f"\nProbe-internal combat calls: {len(combat_in_probe)} ({probe_combat_total:.1f}s)")

# Shop-specific: how many probe calls per shop visit?
shop_times = timing["shop"]
if shop_times:
    print(f"\nShop detail: {len(shop_times)} visits, avg {sum(shop_times)/len(shop_times):.1f}s each")
    print(f"  Per-shop probe combat calls: {len(combat_in_probe)/max(len(shop_times),1):.0f}")
