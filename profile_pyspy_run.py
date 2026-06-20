#!/usr/bin/env python3
"""py-spy target: one full Act 1 run with SimStrategyAgent + MCTSPlanner.

Run from the sts_agent repo root (needs data/static_potion_costs.json):

    py-spy record -o /tmp/sts_sim_run.svg -- python profile_pyspy_run.py

Tune SIM_* env vars to match the workload you care about (defaults match
profile_decisions.py — lighter than production SimAgent defaults).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.run import run_act1
from sts_agent.strategy.sim_agent import SimStrategyAgent

_DATA = Path(__file__).resolve().parent / "data" / "static_potion_costs.json"


def _load_potion_costs() -> dict:
    with _DATA.open() as f:
        payload = json.load(f)
    return payload.get("static_costs", payload)


def main(*, seed: int | None = None) -> None:
    seed = seed if seed is not None else int(os.environ.get("PROFILE_SEED", "42"))
    max_enc = int(os.environ.get("SIM_MAX_ENCOUNTERS", "3"))
    sim_nodes = int(os.environ.get("SIM_NODES", "500"))
    sim_sims = int(os.environ.get("SIM_SIMS", "50"))
    timeout = int(os.environ.get("SIM_TIMEOUT", "60"))

    agent = SimStrategyAgent(
        max_encounters_to_sim=max_enc,
        sim_nodes=sim_nodes,
        sim_sims=sim_sims,
        timeout_seconds=timeout,
        seed=seed,
    )
    planner = MCTSPlanner(simulations=sim_nodes, max_nodes=sim_nodes, seed=seed)
    planner.static_potion_costs = _load_potion_costs()

    result = run_act1(planner, seed=seed, strategy_agent=agent, use_map=True)
    print(
        f"seed={seed} victory={result.victory} "
        f"floors={result.floors_cleared}/{result.total_floors} "
        f"hp={result.final_hp}/{result.max_hp}"
    )
    print("probe_stats", agent.probe_stats)


if __name__ == "__main__":
    main()
