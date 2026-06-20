#!/usr/bin/env python3
"""Battle-layer microbench: MCTS early-stop modes vs full budget.

Compares baseline (no early stop) against pv_terminal, root_stable, and
combined arms across a fixed encounter corpus and simulation budgets.
Writes JSON summary to bench_pv_stop/summary.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sts_env.combat import Combat
from sts_env.combat.encounters import jaw_worm
from sts_env.combat.player_state import PlayerState

from sts_agent.battle import MCTSPlanner, run_planner
from sts_agent.battle.mcts import _action_concept_key

BenchMode = Literal["baseline", "pv_terminal", "root_stable", "combined"]

ALL_MODES: list[BenchMode] = ["baseline", "pv_terminal", "root_stable", "combined"]


def _make_cultist(
    seed: int = 0, enemy_hp: int = 12, player_hp: int = 80
) -> Combat:
    combat = Combat(
        PlayerState(
            deck=["Strike"] * 5 + ["Defend"] * 4 + ["Bash"],
            player_hp=player_hp,
            player_max_hp=player_hp,
        ),
        ["Cultist"],
        seed,
    )
    combat._state.enemies[0].hp = enemy_hp
    combat._state.enemies[0].max_hp = enemy_hp
    return combat


def _advance_combat(combat: Combat, turns: int) -> Combat:
    """Greedy-rollout advance by up to ``turns`` player turns."""
    c = combat.clone()
    for _ in range(turns):
        if c.observe().done:
            break
        start_turn = c.observe().turn
        while not c.observe().done and c.observe().turn == start_turn:
            actions = c.valid_actions()
            if not actions:
                break
            c.step(actions[0])
        if c.observe().done:
            break
    return c


@dataclass
class BenchCase:
    bucket: str
    label: str
    combat: Combat
    seed: int


def _build_corpus() -> list[BenchCase]:
    cases: list[BenchCase] = []
    cases.append(
        BenchCase("obvious_kill", "cultist_hp1", _make_cultist(seed=0, enemy_hp=1), 0)
    )
    cases.append(
        BenchCase("short_fight", "cultist_hp12", _make_cultist(seed=0, enemy_hp=12), 0)
    )
    cases.append(
        BenchCase(
            "multi_turn",
            "jaw_worm_t0",
            jaw_worm(0, PlayerState.ironclad_starter()),
            0,
        )
    )
    cases.append(
        BenchCase(
            "mid_combat",
            "jaw_worm_t2",
            _advance_combat(jaw_worm(0, PlayerState.ironclad_starter()), turns=2),
            0,
        )
    )
    cases.append(
        BenchCase("high_hp", "cultist_hp80", _make_cultist(seed=0, enemy_hp=80), 0)
    )
    return cases


BUDGETS = [500, 1000, 5000, 10000]


@dataclass
class RunResult:
    mode: BenchMode
    bucket: str
    label: str
    simulations: int
    seed: int
    baseline_sims: float
    arm_sims: float
    baseline_time: float
    arm_time: float
    action_match: bool
    root_lex_match: bool
    damage_delta: int | None
    pv_terminal: bool
    pv_zero_damage_confirmed: bool
    baseline_pv_terminal: bool
    root_stable: bool
    early_stop_reason: str
    stop_sim_fraction: float


def _concept_key(action, combat: Combat) -> tuple:
    return _action_concept_key(action, combat)


def _planner_for_mode(mode: BenchMode, *, simulations: int, seed: int) -> MCTSPlanner:
    if mode == "baseline":
        return MCTSPlanner(simulations=simulations, seed=seed)
    if mode == "pv_terminal":
        return MCTSPlanner(simulations=simulations, seed=seed, pv_early_stop=True)
    if mode == "root_stable":
        return MCTSPlanner(
            simulations=simulations, seed=seed, root_stable_early_stop=True
        )
    return MCTSPlanner(
        simulations=simulations,
        seed=seed,
        pv_early_stop=True,
        root_stable_early_stop=True,
    )


def _run_baseline(case: BenchCase, simulations: int) -> tuple[Any, dict[str, Any], float]:
    combat = case.combat.clone()
    planner = MCTSPlanner(simulations=simulations, seed=case.seed)
    t0 = time.perf_counter()
    action = planner.act(combat)
    elapsed = time.perf_counter() - t0
    return action, planner.last_stats, elapsed


def _run_arm(case: BenchCase, simulations: int, mode: BenchMode) -> RunResult:
    action_base, stats_base, time_base = _run_baseline(case, simulations)

    combat_arm = case.combat.clone()
    planner_arm = _planner_for_mode(mode, simulations=simulations, seed=case.seed)
    t0 = time.perf_counter()
    action_arm = planner_arm.act(combat_arm)
    time_arm = time.perf_counter() - t0
    stats_arm = planner_arm.last_stats

    lex_base = _concept_key(action_base, case.combat)
    lex_arm = _concept_key(action_arm, case.combat)
    action_match = action_arm == action_base
    root_lex_match = lex_arm == lex_base

    damage_delta: int | None = None
    if not action_match:
        dmg_base = _damage_from_action(case.combat, action_base, case.seed)
        dmg_arm = _damage_from_action(case.combat, action_arm, case.seed)
        damage_delta = dmg_arm - dmg_base

    return RunResult(
        mode=mode,
        bucket=case.bucket,
        label=case.label,
        simulations=simulations,
        seed=case.seed,
        baseline_sims=stats_base["simulations"],
        arm_sims=stats_arm["simulations"],
        baseline_time=time_base,
        arm_time=time_arm,
        action_match=action_match,
        root_lex_match=root_lex_match,
        damage_delta=damage_delta,
        pv_terminal=bool(stats_arm.get("pv_terminal", 0)),
        pv_zero_damage_confirmed=bool(stats_arm.get("pv_zero_damage_confirmed", 0)),
        baseline_pv_terminal=bool(stats_base.get("pv_terminal", 0)),
        root_stable=bool(stats_arm.get("root_stable", 0)),
        early_stop_reason=str(stats_arm.get("early_stop_reason", "")),
        stop_sim_fraction=stats_arm["simulations"] / simulations,
    )


def _damage_from_action(combat: Combat, action, seed: int) -> int:
    """Play ``action`` then finish combat with a fresh MCTS planner."""
    c = combat.clone()
    c.step(action)
    if c.observe().done:
        return c.damage_taken
    planner = MCTSPlanner(simulations=500, seed=seed)
    return run_planner(planner, c)


def _aggregate_mode(results: list[RunResult]) -> dict[str, Any]:
    by_bucket: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        by_bucket[r.bucket].append(r)

    bucket_stats: dict[str, Any] = {}
    mismatches: list[dict[str, Any]] = []

    for bucket, rows in sorted(by_bucket.items()):
        sim_savings = [1 - r.arm_sims / r.baseline_sims for r in rows]
        time_savings = [1 - r.arm_time / r.baseline_time for r in rows]
        stop_fracs = [r.stop_sim_fraction for r in rows]
        action_matches = [r.action_match for r in rows]
        root_lex_matches = [r.root_lex_match for r in rows]
        zero_dmg = [r.pv_zero_damage_confirmed for r in rows]
        pv_terminal_rate = [r.pv_terminal for r in rows]
        root_stable_rate = [r.root_stable for r in rows]

        bucket_stats[bucket] = {
            "n": len(rows),
            "sim_savings_mean": statistics.mean(sim_savings),
            "sim_savings_median": statistics.median(sim_savings),
            "time_savings_mean": statistics.mean(time_savings),
            "time_savings_median": statistics.median(time_savings),
            "stop_sim_fraction_mean": statistics.mean(stop_fracs),
            "action_match_rate": sum(action_matches) / len(rows),
            "root_lex_match_rate": sum(root_lex_matches) / len(rows),
            "pv_zero_damage_confirmed_rate": sum(zero_dmg) / len(rows),
            "pv_terminal_rate": sum(pv_terminal_rate) / len(rows),
            "root_stable_rate": sum(root_stable_rate) / len(rows),
        }

        for r in rows:
            if not r.action_match:
                mismatches.append(
                    {
                        "mode": r.mode,
                        "bucket": r.bucket,
                        "label": r.label,
                        "simulations": r.simulations,
                        "damage_delta": r.damage_delta,
                        "stop_sim_fraction": r.stop_sim_fraction,
                        "early_stop_reason": r.early_stop_reason,
                    }
                )

    overall_sim = statistics.mean([1 - r.arm_sims / r.baseline_sims for r in results])
    overall_time = statistics.mean([1 - r.arm_time / r.baseline_time for r in results])
    overall_match = sum(r.action_match for r in results) / len(results)

    return {
        "n_cases": len(results),
        "overall": {
            "sim_savings_mean": overall_sim,
            "time_savings_mean": overall_time,
            "action_match_rate": overall_match,
        },
        "by_bucket": bucket_stats,
        "mismatches": mismatches[:20],
    }


def _verdict_for_mode(mode: BenchMode, summary: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    bucket_stats = summary["by_bucket"]
    if mode == "pv_terminal":
        ok = bucket_stats.get("obvious_kill", {})
        if ok.get("sim_savings_mean", 0) > 0.5 and ok.get("action_match_rate", 0) == 1.0:
            lines.append(
                "obvious_kill: strong sim savings with 0 mismatches (pv_terminal)"
            )
        sf = bucket_stats.get("short_fight", {})
        if sf.get("sim_savings_mean", 0) > 0.5 and sf.get("action_match_rate", 0) == 1.0:
            lines.append("short_fight: good sim savings with 0 mismatches (pv_terminal)")
    elif mode == "root_stable":
        for bucket in ("multi_turn", "mid_combat", "high_hp"):
            b = bucket_stats.get(bucket, {})
            if b.get("sim_savings_mean", 0) > 0.2 and b.get("action_match_rate", 0) == 1.0:
                lines.append(
                    f"{bucket}: sim savings >20% with 0 mismatches (root_stable)"
                )
            elif b.get("sim_savings_mean", 0) < 0.1:
                overhead = -b.get("time_savings_mean", 0)
                if overhead > 0.05:
                    lines.append(
                        f"{bucket}: no sim savings; ~{overhead:.0%} slower (root_stable)"
                    )
                else:
                    lines.append(f"{bucket}: no sim savings (root_stable)")
    elif mode == "combined":
        if bucket_stats.get("obvious_kill", {}).get("action_match_rate", 0) == 1.0:
            lines.append("combined: obvious_kill action match OK")
        hard_ok = all(
            bucket_stats.get(b, {}).get("action_match_rate", 0) == 1.0
            for b in ("multi_turn", "mid_combat", "high_hp")
        )
        if hard_ok:
            lines.append("combined: hard buckets action match OK")

    if summary.get("overall", {}).get("action_match_rate", 1.0) == 1.0:
        lines.append(f"{mode}: action_match_rate=100%")
    return lines


def _aggregate(results: list[RunResult]) -> dict[str, Any]:
    by_mode: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        by_mode[r.mode].append(r)

    mode_summaries: dict[str, Any] = {}
    all_verdict: list[str] = []
    all_mismatches: list[dict[str, Any]] = []

    for mode, rows in sorted(by_mode.items()):
        summary = _aggregate_mode(rows)
        mode_summaries[mode] = summary
        all_mismatches.extend(summary["mismatches"])
        all_verdict.extend(_verdict_for_mode(mode, summary))

    all_verdict.append(
        "Recommendation: keep early stop off by default until bench confirms "
        "action_match_rate=100% for your deployment modes"
    )

    return {
        "by_mode": mode_summaries,
        "mismatches": all_mismatches[:20],
        "verdict": all_verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCTS early-stop microbench")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("bench_pv_stop"),
        help="Output directory for summary.json",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="*",
        default=BUDGETS,
        help="Simulation budgets to sweep",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        choices=ALL_MODES,
        default=ALL_MODES,
        help="Early-stop arms to benchmark (baseline always computed per arm run)",
    )
    args = parser.parse_args(argv)

    corpus = _build_corpus()
    results: list[RunResult] = []

    for case in corpus:
        for budget in args.budgets:
            for mode in args.modes:
                if mode == "baseline":
                    continue
                results.append(_run_arm(case, budget, mode))

    summary = _aggregate(results)
    summary["budgets"] = args.budgets
    summary["modes"] = args.modes
    summary["cases"] = [
        {"bucket": c.bucket, "label": c.label, "seed": c.seed} for c in corpus
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSummary written to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
