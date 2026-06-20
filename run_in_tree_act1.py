#!/usr/bin/env python3
"""Full Act 1 run comparing MCTS rollout modes (heuristic vs in_tree)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Literal

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.run import format_potion_log, run_act1
from sts_agent.strategy import SimStrategyAgent
from sts_agent.tracing import setup_tracing

DEFAULT_SIMS = 1_000
DEFAULT_NODES = 100_000
RolloutMode = Literal["heuristic", "in_tree"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Act 1 SimStrategyAgent run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMS)
    parser.add_argument("--max-nodes", type=int, default=DEFAULT_NODES)
    parser.add_argument(
        "--rollout-mode",
        choices=("heuristic", "in_tree"),
        default="in_tree",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Default: bench_rollout/{mode}_act1_result.json",
    )
    parser.add_argument("--linear", action="store_true", help="8-floor linear map")
    parser.add_argument("--experiment", default="sts-agent-rollout-compare")
    args = parser.parse_args(argv)

    rollout_mode: RolloutMode = args.rollout_mode  # type: ignore[assignment]
    out_path = args.out or Path(
        f"bench_rollout/{rollout_mode}_act1_result.json"
    )

    setup_tracing(experiment_name=args.experiment)

    planner = MCTSPlanner(
        simulations=args.simulations,
        max_nodes=args.max_nodes,
        seed=args.seed,
        rollout_mode=rollout_mode,
    )
    agent = SimStrategyAgent(
        max_encounters_to_sim=3,
        sim_nodes=args.max_nodes,
        sim_sims=args.simulations,
        seed=args.seed,
        rollout_mode=rollout_mode,
    )

    t0 = time.perf_counter()
    result = run_act1(
        planner,
        seed=args.seed,
        strategy_agent=agent,
        use_map=not args.linear,
    )
    elapsed = time.perf_counter() - t0

    summary = {
        "seed": args.seed,
        "rollout_mode": rollout_mode,
        "simulations": args.simulations,
        "max_nodes": args.max_nodes,
        "victory": result.victory,
        "floors_cleared": result.floors_cleared,
        "total_floors": result.total_floors,
        "final_hp": result.final_hp,
        "max_hp": result.max_hp,
        "damage_taken_total": result.damage_taken_total,
        "cards_added": result.cards_added,
        "elapsed_seconds": round(elapsed, 1),
        "probe_stats": agent.probe_stats,
        "potion_log": format_potion_log(result),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nWritten to {out_path}")
    return 0 if result.victory else 1


if __name__ == "__main__":
    sys.exit(main())
