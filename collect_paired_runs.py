#!/usr/bin/env python3
"""Paired-run data collection for strategic card value estimation.

For each seed:
  1. Run a **baseline** Act 1 run (SimStrategyAgent, normal decisions).
  2. Extract all ``pick_card`` decisions from the baseline.
  3. Pick one decision and override it with a *different* card choice.
  4. Run the **counterfactual** (same seed, one decision changed).
  5. Emit a paired JSONL record comparing outcomes.

Output format (one JSON per line)::

    {
      "seed": 42,
      "floor": 5,
      "decision_type": "pick_card",
      "card_choices": ["Inflame", "Carnage", "FeelNoPain"],
      "baseline_pick": "Inflame",
      "counterfactual_pick": "Carnage",
      "baseline": {"victory": false, "floors_cleared": 15, ...},
      "counterfactual": {"victory": true, "floors_cleared": 16, ...},
      "baseline_cards": [...],
      "counterfactual_cards": [...],
      "elapsed_seconds": 123.4
    }

Usage::

    uv run python collect_paired_runs.py --count 10000 --workers 4 \\
        --output data/paired_runs.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.run import run_act1
from sts_agent.science import DecisionOverride, run_for_science
from sts_agent.strategy.sim_agent import SimStrategyAgent
from sts_agent.tracing import setup_tracing

log = logging.getLogger(__name__)

# -----------------------------------------------------------------------
# Result helpers
# -----------------------------------------------------------------------


def _result_metrics(result: Any) -> dict[str, Any]:
    """Compact dict of run outcome for comparison."""
    return {
        "victory": result.victory,
        "floors_cleared": result.floors_cleared,
        "total_floors": result.total_floors,
        "final_hp": result.final_hp,
        "max_hp": result.max_hp,
        "damage_taken_total": result.damage_taken_total,
        "cards_added": list(result.cards_added),
        "damage_per_floor": list(result.damage_per_floor),
        "encounter_types": list(result.encounter_types),
        "potion_log": [
            {"potion_id": e.potion_id, "gained_floor": e.gained_floor, "spent_floor": e.spent_floor}
            for e in result.potion_log
        ],
    }


def _extract_card_picks(agent: SimStrategyAgent) -> list[dict[str, Any]]:
    """Extract pick_card decisions from a completed baseline run."""
    picks = []
    for rec in agent.probe_collector.records:
        if rec.decision_type != "pick_card":
            continue
        picks.append(
            {
                "floor": rec.floor,
                "card_choices": list(rec.card_choices or []),
                "pick": rec.pick,
            }
        )
    return picks


def _choose_override(
    picks: list[dict[str, Any]], seed: int
) -> tuple[int, str, list[str], str] | None:
    """Pick one card-pick decision to override.

    Returns (floor, baseline_pick, card_choices, counterfactual_pick) or None.
    """
    # Only consider picks where there's an alternative
    viable = []
    for p in picks:
        choices = p["card_choices"]
        baseline = p["pick"]
        alternatives = [c for c in choices if c != baseline]
        if alternatives and baseline is not None:
            viable.append((p, alternatives))

    if not viable:
        return None

    rng = random.Random(seed ^ 0xC0FFEE)
    chosen, alternatives = rng.choice(viable)
    cf_pick = rng.choice(alternatives)
    return (
        chosen["floor"],
        chosen["pick"],
        chosen["card_choices"],
        cf_pick,
    )


# -----------------------------------------------------------------------
# Single seed worker
# -----------------------------------------------------------------------


@dataclass
class PairedResult:
    seed: int
    pair_data: dict[str, Any] | None
    error: str | None = None
    elapsed: float = 0.0


def _run_one_seed(
    seed: int,
    *,
    sim_nodes: int,
    sim_sims: int,
    combat_nodes: int,
    combat_sims: int,
    max_encounters: int,
    decision_timeout: int,
    experiment: str,
    use_map: bool,
    static_potion_costs: dict[str, float] | None = None,
) -> PairedResult:
    """Run one baseline + one counterfactual for a single seed."""
    setup_tracing(experiment_name=experiment)
    t0 = time.time()

    # --- 1. Baseline run ---
    baseline_agent = SimStrategyAgent(
        max_encounters_to_sim=max_encounters,
        sim_nodes=sim_nodes,
        sim_sims=sim_sims,
        timeout_seconds=decision_timeout,
        seed=seed,
    )
    if static_potion_costs:
        baseline_agent.static_potion_costs = static_potion_costs
    planner = MCTSPlanner(simulations=combat_sims, max_nodes=combat_nodes, seed=seed)

    try:
        with mlflow.start_run(run_name=f"baseline seed={seed}"):
            mlflow.log_params(
                {
                    "agent": "sim",
                    "seed": str(seed),
                    "role": "baseline",
                    "sim_nodes": str(sim_nodes),
                    "sim_sims": str(sim_sims),
                }
            )
            baseline_result = run_act1(
                planner, seed=seed, strategy_agent=baseline_agent, use_map=use_map
            )
            mlflow.log_metrics(
                {
                    "victory": float(baseline_result.victory),
                    "floors_cleared": float(baseline_result.floors_cleared),
                    "final_hp": float(baseline_result.final_hp),
                }
            )
            parent_run_id = mlflow.active_run().info.run_id
    except Exception as exc:
        return PairedResult(
            seed=seed,
            pair_data=None,
            error=f"baseline: {type(exc).__name__}: {exc}",
            elapsed=time.time() - t0,
        )

    # --- 2. Extract card picks & choose override ---
    card_picks = _extract_card_picks(baseline_agent)
    override_info = _choose_override(card_picks, seed)

    if override_info is None:
        return PairedResult(
            seed=seed,
            pair_data=None,
            error="no viable card pick to override",
            elapsed=time.time() - t0,
        )

    floor, baseline_pick, card_choices, cf_pick = override_info

    # --- 3. Counterfactual run ---
    override = DecisionOverride(
        floor=floor,
        decision_type="pick_card",
        counterfactual=cf_pick,
        baseline=baseline_pick,
    )

    cf_agent = SimStrategyAgent(
        max_encounters_to_sim=max_encounters,
        sim_nodes=sim_nodes,
        sim_sims=sim_sims,
        timeout_seconds=decision_timeout,
        seed=seed,
    )
    if static_potion_costs:
        cf_agent.static_potion_costs = static_potion_costs
    cf_planner = MCTSPlanner(simulations=combat_sims, max_nodes=combat_nodes, seed=seed)

    try:
        cf_result = run_for_science(
            cf_planner,
            seed=seed,
            override=override,
            strategy_agent=cf_agent,
            parent_run_id=parent_run_id,
            use_map=use_map,
            run_name=f"science seed={seed} floor={floor} {baseline_pick}->{cf_pick}",
        )
    except Exception as exc:
        return PairedResult(
            seed=seed,
            pair_data=None,
            error=f"counterfactual: {type(exc).__name__}: {exc}",
            elapsed=time.time() - t0,
        )

    elapsed = time.time() - t0

    pair_data = {
        "seed": seed,
        "floor": floor,
        "decision_type": "pick_card",
        "card_choices": card_choices,
        "baseline_pick": baseline_pick,
        "counterfactual_pick": cf_pick,
        "baseline": _result_metrics(baseline_result),
        "counterfactual": _result_metrics(cf_result),
        "all_card_picks": card_picks,
        "elapsed_seconds": round(elapsed, 1),
    }

    return PairedResult(
        seed=seed,
        pair_data=pair_data,
        elapsed=elapsed,
    )


def _run_one_packed(packed: tuple) -> PairedResult:
    """Multiprocessing unpacker."""
    (
        seed,
        sim_nodes,
        sim_sims,
        combat_nodes,
        combat_sims,
        max_encounters,
        decision_timeout,
        experiment,
        use_map,
        static_potion_costs,
    ) = packed
    return _run_one_seed(
        seed,
        sim_nodes=sim_nodes,
        sim_sims=sim_sims,
        combat_nodes=combat_nodes,
        combat_sims=combat_sims,
        max_encounters=max_encounters,
        decision_timeout=decision_timeout,
        experiment=experiment,
        use_map=use_map,
        static_potion_costs=static_potion_costs,
    )


# -----------------------------------------------------------------------
# JSONL writer (multiprocessing-safe via queue)
# -----------------------------------------------------------------------


def _jsonl_writer(queue: mp.Queue, output_path: Path) -> None:
    """Process that flushes paired results to JSONL."""
    with output_path.open("a", encoding="utf-8") as fh:
        while True:
            item = queue.get()
            if item is None:  # sentinel
                break
            fh.write(json.dumps(item, default=str) + "\n")
            fh.flush()


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect paired-run data for strategic card value"
    )
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/paired_runs.jsonl"),
        help="JSONL output path (appended)",
    )
    # MCTS budgets — tuned for speed
    parser.add_argument("--sim-nodes", type=int, default=500)
    parser.add_argument("--sim-sims", type=int, default=50)
    parser.add_argument("--combat-nodes", type=int, default=500)
    parser.add_argument("--combat-sims", type=int, default=500)
    parser.add_argument("--max-encounters", type=int, default=3)
    parser.add_argument("--decision-timeout", type=int, default=60)
    parser.add_argument(
        "--linear", action="store_true", help="Use linear map (no branching)"
    )
    parser.add_argument(
        "--experiment",
        default="sts-paired-runs",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress every N completed seeds",
    )
    parser.add_argument(
        "--static-potion-costs",
        type=str,
        default=None,
        help="Path to JSON file with static potion costs (disables dynamic probes)",
    )
    args = parser.parse_args(argv)

    use_map = not args.linear
    setup_tracing(experiment_name=args.experiment)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    seeds = [args.seed_start + i for i in range(args.count)]
    t0 = time.time()

    # Writer queue
    ctx = mp.get_context("spawn")
    writer_queue: mp.Queue = ctx.Queue()
    writer_proc = ctx.Process(
        target=_jsonl_writer, args=(writer_queue, args.output), daemon=True
    )
    writer_proc.start()

    # Load static potion costs if provided
    static_costs = None
    if args.static_potion_costs:
        with open(args.static_potion_costs) as f:
            data = json.load(f)
            # Accept either {"static_costs": {...}} or bare {...}
            static_costs = data.get("static_costs", data)
        log.info("Using static potion costs: %s", static_costs)

    tasks = [
        (
            seed,
            args.sim_nodes,
            args.sim_sims,
            args.combat_nodes,
            args.combat_sims,
            args.max_encounters,
            args.decision_timeout,
            args.experiment,
            use_map,
            static_costs,
        )
        for seed in seeds
    ]

    completed = 0
    errors = 0
    total_elapsed = 0.0

    with ctx.Pool(processes=args.workers) as pool:
        for result in pool.imap_unordered(_run_one_packed, tasks):
            completed += 1
            total_elapsed += result.elapsed

            if result.pair_data is not None:
                writer_queue.put(result.pair_data)
            else:
                errors += 1
                log.warning("seed %d failed: %s", result.seed, result.error)
                writer_queue.put(
                    {
                        "seed": result.seed,
                        "error": result.error,
                        "elapsed_seconds": round(result.elapsed, 1),
                    }
                )

            if completed % args.progress_every == 0:
                wall = time.time() - t0
                rate = completed / wall
                eta = (args.count - completed) / rate if rate > 0 else float("inf")
                print(
                    f"  [{completed}/{args.count}] "
                    f"errors={errors} "
                    f"wall={wall:.0f}s "
                    f"rate={rate:.1f}/s "
                    f"ETA={eta / 3600:.1f}h"
                )

    # Signal writer to finish
    writer_queue.put(None)
    writer_queue.close()
    writer_queue.join_thread()

    wall = time.time() - t0
    successes = completed - errors
    summary = {
        "total": args.count,
        "completed": completed,
        "successes": successes,
        "errors": errors,
        "wall_seconds": round(wall, 1),
        "avg_per_seed_seconds": round(total_elapsed / completed, 1) if completed else 0,
        "throughput": round(completed / wall, 2) if wall > 0 else 0,
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))

    summary_path = args.output.parent / "paired_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to {summary_path}")

    return 1 if errors > successes else 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    sys.exit(main())
