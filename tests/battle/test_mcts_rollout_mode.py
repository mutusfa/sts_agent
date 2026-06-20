"""Tests for MCTS rollout_mode (heuristic vs in_tree)."""

from __future__ import annotations

import pytest

from sts_env.combat import Combat
from sts_env.combat.player_state import PlayerState

from sts_agent.battle import MCTSPlanner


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


def test_in_tree_act_returns_valid_action():
    combat = _make_cultist()
    planner = MCTSPlanner(simulations=50, seed=0, rollout_mode="in_tree")
    action = planner.act(combat)
    assert action in combat.valid_actions()


def test_in_tree_high_terminal_frac_on_obvious_kill():
    combat = _make_cultist(enemy_hp=1)
    planner = MCTSPlanner(simulations=100, seed=0, rollout_mode="in_tree")
    planner.act(combat)
    stats = planner.last_stats
    assert stats["rollout_mode_in_tree"] == 1.0
    assert stats["terminal_during_selection_frac"] >= 0.9
    assert stats["in_tree_terminal_frac"] >= 0.9


def test_heuristic_is_default_rollout_mode():
    combat = _make_cultist()
    planner = MCTSPlanner(simulations=20, seed=0)
    planner.act(combat)
    assert planner.last_stats["rollout_mode_in_tree"] == 0.0


def test_root_cache_hit_false_on_first_act():
    combat = _make_cultist()
    planner = MCTSPlanner(simulations=20, seed=0)
    planner.act(combat)
    assert planner.last_stats["root_cache_hit"] == 0.0


@pytest.mark.slow
def test_in_tree_full_combat_completes():
    from sts_agent.battle import run_planner

    combat = _make_cultist(enemy_hp=12)
    planner = MCTSPlanner(simulations=50, seed=0, rollout_mode="in_tree")
    damage = run_planner(planner, combat)
    assert combat.observe().done
    assert damage >= 0
