#!/usr/bin/env python3
"""Profile MCTS early-stop firing rates and simulation usage."""
import json
import time
from collections import Counter

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.run import run_act1
from sts_agent.strategy.sim_agent import SimStrategyAgent
from sts_agent.tracing import setup_tracing

# Collect early_stop stats from every planner.act call
all_stats = []

orig_act = MCTSPlanner.act
def stats_act(self, combat):
    result = orig_act(self, combat)
    s = self.last_stats.copy()
    all_stats.append(s)
    return result
MCTSPlanner.act = stats_act

setup_tracing(experiment_name="early-stop-profile")

with open("data/static_potion_costs.json") as f:
    costs_data = json.load(f)
    costs = costs_data.get("static_costs", costs_data)

for seed in range(5):
    agent = SimStrategyAgent(
        max_encounters_to_sim=3, sim_nodes=500, sim_sims=50,
        timeout_seconds=60, seed=seed,
    )
    planner = MCTSPlanner(simulations=500, max_nodes=500, seed=seed)
    planner.static_potion_costs = costs
    result = run_act1(planner, seed=seed, strategy_agent=agent, use_map=True)
    print(f"  seed {seed}: victory={result.victory} floors={result.floors_cleared}")

print(f"\n=== EARLY STOP STATS ({len(all_stats)} act() calls) ===\n")

reasons = Counter(s.get("early_stop_reason", "none") for s in all_stats)
print("early_stop_reason distribution:")
for reason, count in reasons.most_common():
    pct = count / len(all_stats) * 100
    print(f"  {reason:20s} {count:5d} ({pct:5.1f}%)")

# Simulation usage
sims_budget = 500
sim_used = [s.get("simulations", s.get("simulations_run", sims_budget)) for s in all_stats]
avg_sims = sum(sim_used) / len(sim_used)
full_budget = sum(1 for s in sim_used if s >= sims_budget - 1)
pct_full = full_budget / len(sim_used) * 100
print(f"\nsimulation usage: avg={avg_sims:.0f}/{sims_budget} ({avg_sims/sims_budget*100:.0f}%)")
print(f"  full budget used: {full_budget}/{len(sim_used)} ({pct_full:.1f}%)")

# pv_early_stop_sim ratio
pv_sims = [s.get("simulations", 0) for s in all_stats if s.get("early_stop_reason") == "pv_terminal"]
if pv_sims:
    print(f"\npv_terminal stops: avg sims used={sum(pv_sims)/len(pv_sims):.0f}/{sims_budget}")

root_sims = [s.get("simulations", 0) for s in all_stats if s.get("early_stop_reason") == "root_stable"]
if root_sims:
    print(f"root_stable stops: avg sims used={sum(root_sims)/len(root_sims):.0f}/{sims_budget}")

# Time saved estimate
total_sims_used = sum(sim_used)
total_sims_budget = len(sim_used) * sims_budget
saved = total_sims_budget - total_sims_used
print(f"\nTotal sims: {total_sims_used:,} / {total_sims_budget:,} (saved {saved:,} = {saved/total_sims_budget*100:.1f}%)")
