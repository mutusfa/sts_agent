"""Tests for MCTS PV-terminal early stopping."""

from __future__ import annotations

import math

import pytest

from sts_env.combat import Combat
from sts_env.combat.player_state import PlayerState

from sts_agent.battle import MCTSPlanner
from sts_agent.battle.mcts import _mcts_state_key


def _make_cultist(seed: int = 0, enemy_hp: int = 12, player_hp: int = 80) -> Combat:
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


TELEMETRY_KEYS = {
    "pv_terminal",
    "pv_early_stop_sim",
    "pv_zero_damage_confirmed",
}


def test_expanded_edges_store_child_state_key():
    """Expanded edges must cache child state keys for pointer-walk PV descent."""
    combat = _make_cultist(seed=0, enemy_hp=1)
    planner = MCTSPlanner(simulations=50, seed=0)
    planner.act(combat)
    root = planner._node_store[_mcts_state_key(combat)]
    visited = [e for e in root.edges.values() if e.n > 0]
    assert visited, "expected at least one visited root edge"
    assert all(e.child_state_key is not None for e in visited)


def test_obvious_kill_pv_terminal_edge_leads_to_terminal():
    """Killing blow along PV should be marked terminal without replaying combat."""
    combat = _make_cultist(seed=0, enemy_hp=1)
    planner = MCTSPlanner(simulations=200, seed=0, pv_early_stop=True)
    planner.act(combat)
    root = planner._node_store[_mcts_state_key(combat)]
    visited = [e for e in root.edges.values() if e.n > 0]
    assert visited, "expected at least one visited root edge"
    top_edge = max(visited, key=lambda e: e.n)
    assert top_edge.leads_to_terminal


def test_pv_check_period_is_sqrt_simulations():
    planner = MCTSPlanner(simulations=1000, seed=0)
    assert planner._pv_check_period() == 31
    assert MCTSPlanner(simulations=1, seed=0)._pv_check_period() == 1


def test_pv_early_stop_telemetry_keys_present():
    """last_stats must expose PV early-stop telemetry keys."""
    combat = _make_cultist()
    planner = MCTSPlanner(simulations=50, seed=0)
    planner.act(combat)
    assert TELEMETRY_KEYS.issubset(planner.last_stats), (
        f"Missing keys: {TELEMETRY_KEYS - set(planner.last_stats)}"
    )


def test_pv_early_stop_fires_on_obvious_kill():
    """With pv_early_stop=True on a 1-HP cultist, sims should stop before budget."""
    combat = _make_cultist(seed=0, enemy_hp=1)
    planner = MCTSPlanner(simulations=1000, seed=0, pv_early_stop=True)
    planner.act(combat)
    stats = planner.last_stats
    assert stats["pv_terminal"] == 1.0
    assert stats["simulations"] < 1000
    assert stats["pv_early_stop_sim"] < 1000


def test_pv_early_stop_same_action_as_baseline():
    """Early stop must not change the chosen action on an obvious kill."""
    combat = _make_cultist(seed=0, enemy_hp=1)
    baseline = MCTSPlanner(simulations=1000, seed=0, pv_early_stop=False)
    early = MCTSPlanner(simulations=1000, seed=0, pv_early_stop=True)
    action_baseline = baseline.act(combat.clone())
    action_early = early.act(combat.clone())
    assert action_early == action_baseline


def test_pv_zero_damage_confirmed_on_obvious_kill():
    """Obvious kill should confirm zero damage along the PV."""
    combat = _make_cultist(seed=0, enemy_hp=1)
    planner = MCTSPlanner(simulations=1000, seed=0, pv_early_stop=True)
    planner.act(combat)
    assert planner.last_stats["pv_zero_damage_confirmed"] == 1.0


def test_pv_early_stop_sim_equals_budget_when_disabled():
    """Without early stop, pv_early_stop_sim should equal simulations run."""
    combat = _make_cultist(seed=0, enemy_hp=80)
    planner = MCTSPlanner(simulations=200, seed=0, pv_early_stop=False)
    planner.act(combat)
    stats = planner.last_stats
    assert stats["pv_early_stop_sim"] == stats["simulations"]


@pytest.mark.slow
def test_pv_early_stop_action_match_multi_turn():
    """On jaw worm, early stop should usually agree with full budget."""
    from sts_env.combat.encounters import jaw_worm

    combat = jaw_worm(0, PlayerState.ironclad_starter())
    baseline = MCTSPlanner(simulations=1000, seed=0, pv_early_stop=False)
    early = MCTSPlanner(simulations=1000, seed=0, pv_early_stop=True)
    action_baseline = baseline.act(combat.clone())
    action_early = early.act(combat.clone())
    assert action_early == action_baseline
