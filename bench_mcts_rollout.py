#!/usr/bin/env python3
"""Full-combat wallclock benchmark: heuristic rollout vs in-tree MCTS."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sts_env.combat import Combat
from sts_env.combat.encounters import jaw_worm
from sts_env.combat.player_state import PlayerState

from sts_agent.battle.mcts import MCTSPlanner

RolloutMode = Literal["heuristic", "in_tree"]

DEFAULT_BUDGETS = [100, 500, 1000]


def _make_cultist(seed: int = 0, enemy_hp: int = 12) -> Combat:
    combat = Combat(
        PlayerState(
            deck=["Strike"] * 5 + ["Defend"] * 4 + ["Bash"],
            player_hp=80,
            player_max_hp=80,
        ),
        ["Cultist"],
        seed,
    )
    combat._state.enemies[0].hp = enemy_hp
    combat._state.enemies[0].max_hp = enemy_hp
    return combat


@dataclass
class EncounterSpec:
    label: str
    factory: str  # for json only
    seed: int = 0


def _build_corpus(labels: list[str] | None) -> list[tuple[str, Combat]]:
    all_encounters: dict[str, Combat] = {
        "cultist_hp1": _make_cultist(seed=0, enemy_hp=1),
        "cultist_hp12": _make_cultist(seed=0, enemy_hp=12),
        "jaw_worm": jaw_worm(0, PlayerState.ironclad_starter()),
        "cultist_hp80": _make_cultist(seed=0, enemy_hp=80),
    }
    keys = labels if labels else list(all_encounters.keys())
    return [(k, all_encounters[k].clone()) for k in keys]


def _run_combat_with_cache_stats(
    planner: MCTSPlanner,
    combat: Combat,
    *,
    timeout: float | None,
) -> dict[str, Any]:
    """Mirror run_planner; accumulate per-act cache hits and wall time."""
    t0 = time.perf_counter()
    cache_hits = 0
    act_calls = 0
    last_stats: dict[str, float] = {}

    obs = combat.observe()
    while not obs.done:
        if timeout is not None and time.perf_counter() - t0 > timeout:
            return {
                "completed": False,
                "wall_seconds": time.perf_counter() - t0,
                "cache_hit_rate": cache_hits / act_calls if act_calls else 0.0,
                "act_calls": act_calls,
                "damage_taken": combat.damage_taken,
                "turns": obs.turn,
                "last_stats": last_stats,
            }
        act_calls += 1
        action = planner.act(combat)
        last_stats = planner.last_stats
        if last_stats.get("root_cache_hit", 0.0) > 0:
            cache_hits += 1
        obs, _, _ = combat.step(action)

    elapsed = time.perf_counter() - t0
    return {
        "completed": True,
        "wall_seconds": elapsed,
        "cache_hit_rate": cache_hits / act_calls if act_calls else 0.0,
        "act_calls": act_calls,
        "damage_taken": combat.damage_taken,
        "turns": obs.turn,
        "last_stats": last_stats,
    }


def _run_pair(
    label: str,
    combat: Combat,
    simulations: int,
    *,
    timeout: float | None,
) -> dict[str, Any]:
    results: dict[str, Any] = {"encounter": label, "simulations": simulations}
    for mode in ("heuristic", "in_tree"):
        planner = MCTSPlanner(
            simulations=simulations,
            seed=0,
            rollout_mode=mode,  # type: ignore[arg-type]
        )
        run = _run_combat_with_cache_stats(
            planner, combat.clone(), timeout=timeout
        )
        results[mode] = run
    if (
        results["heuristic"]["completed"]
        and results["in_tree"]["completed"]
        and results["in_tree"]["wall_seconds"] > 0
    ):
        results["heuristic_over_in_tree"] = (
            results["heuristic"]["wall_seconds"]
            / results["in_tree"]["wall_seconds"]
        )
    else:
        results["heuristic_over_in_tree"] = None
    return results


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_encounter: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_encounter.setdefault(row["encounter"], []).append(row)

    summary: dict[str, Any] = {"by_encounter": {}, "verdict": []}

    for enc, enc_rows in sorted(by_encounter.items()):
        enc_summary: dict[str, Any] = {}
        for row in enc_rows:
            sims = row["simulations"]
            key = f"simulations_{sims}"
            h = row["heuristic"]
            it = row["in_tree"]
            enc_summary[key] = {
                "heuristic_seconds": h["wall_seconds"],
                "in_tree_seconds": it["wall_seconds"],
                "heuristic_over_in_tree": row["heuristic_over_in_tree"],
                "heuristic_completed": h["completed"],
                "in_tree_completed": it["completed"],
                "heuristic_damage": h["damage_taken"],
                "in_tree_damage": it["damage_taken"],
                "cache_hit_rate_heuristic": h["cache_hit_rate"],
                "cache_hit_rate_in_tree": it["cache_hit_rate"],
                "heuristic_act_calls": h["act_calls"],
                "in_tree_act_calls": it["act_calls"],
            }
            if row["heuristic_over_in_tree"] is not None:
                ratio = row["heuristic_over_in_tree"]
                faster = "heuristic" if ratio < 1 else "in_tree"
                factor = 1 / ratio if ratio < 1 else ratio
                summary["verdict"].append(
                    f"{enc} @ {sims} sims: {faster} {factor:.1f}x faster "
                    f"(heuristic={h['wall_seconds']:.2f}s, "
                    f"in_tree={it['wall_seconds']:.2f}s, "
                    f"cache_hit heuristic={h['cache_hit_rate']:.0%}, "
                    f"in_tree={it['cache_hit_rate']:.0%})"
                )
            else:
                summary["verdict"].append(
                    f"{enc} @ {sims} sims: incomplete "
                    f"(heuristic={h['completed']}, in_tree={it['completed']})"
                )
        summary["by_encounter"][enc] = enc_summary

    completed = [
        r
        for r in rows
        if r["heuristic"]["completed"] and r["in_tree"]["completed"]
    ]
    if completed:
        ratios = [r["heuristic_over_in_tree"] for r in completed]
        summary["overall"] = {
            "heuristic_over_in_tree_median": statistics.median(ratios),
            "heuristic_over_in_tree_mean": statistics.mean(ratios),
            "n_completed": len(completed),
            "n_total": len(rows),
        }

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark heuristic vs in-tree MCTS full-combat wallclock"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("bench_rollout"),
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="*",
        default=DEFAULT_BUDGETS,
    )
    parser.add_argument(
        "--encounters",
        nargs="*",
        default=None,
        help="Subset of: cultist_hp1 cultist_hp12 jaw_worm cultist_hp80",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Per-run timeout in seconds (default 300)",
    )
    args = parser.parse_args(argv)

    corpus = _build_corpus(args.encounters)
    rows: list[dict[str, Any]] = []

    for label, combat in corpus:
        for budget in args.budgets:
            rows.append(
                _run_pair(
                    label,
                    combat,
                    budget,
                    timeout=args.timeout,
                )
            )

    summary = _aggregate(rows)
    summary["budgets"] = args.budgets
    summary["encounters"] = [label for label, _ in corpus]
    summary["runs"] = rows

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))
    print(f"\nSummary written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
