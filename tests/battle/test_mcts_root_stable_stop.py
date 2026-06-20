"""Tests for MCTS root-stable early stopping."""

from __future__ import annotations

import pytest

from sts_env.combat import Combat
from sts_env.combat.encounters import jaw_worm
from sts_env.combat.player_state import PlayerState

from sts_agent.battle import MCTSPlanner
from sts_agent.battle.mcts import (
    _EdgeStats,
    _Node,
    _ROOT_CONVERGE_MAX_DEPTH,
    _edge_lex_key,
)
from tests.battle.test_mcts import _fill_edge, _make_outcome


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


def _root_with_edges(
    *pairs: tuple[tuple, _EdgeStats],
    untried: list[tuple] | None = None,
) -> _Node:
    root = _Node(state_key=(), untried_action_keys=list(untried or []))
    for key, edge in pairs:
        root.edges[key] = edge
    return root


def _planner(simulations: int = 1000, *, pv_min_n: int | None = 10) -> MCTSPlanner:
    return MCTSPlanner(simulations=simulations, seed=0, pv_min_n=pv_min_n)


def _edge_with_child(
    n: int,
    *,
    child: tuple | None,
    damage: int = 10,
    leads_to_terminal: bool = False,
) -> _EdgeStats:
    edge = _fill_edge(
        [_make_outcome(dead=False, damage_taken=damage, enemy_dmg_dealt=0)] * n
    )
    edge.child_state_key = child
    edge.leads_to_terminal = leads_to_terminal
    return edge


def _link(parent: _Node, concept_key: tuple, edge: _EdgeStats) -> None:
    parent.edges[concept_key] = edge


def test_root_not_stable_when_unexpanded():
    edge = _fill_edge([_make_outcome(dead=False, damage_taken=5, enemy_dmg_dealt=0)] * 50)
    root = _root_with_edges((("A",), edge), untried=[("B",)])
    assert not _planner()._root_is_stable(root)


def test_root_not_stable_when_breadth_gate_fails():
    """Third root edge below min_n blocks stop even if top-two lines converge."""
    KEY_SHARED = ("shared",)
    KEY_A1 = ("a1",)
    KEY_B1 = ("b1",)

    shared = _Node(state_key=KEY_SHARED)
    node_a1 = _Node(state_key=KEY_A1)
    node_b1 = _Node(state_key=KEY_B1)
    _link(node_a1, ("NEXT",), _edge_with_child(50, child=KEY_SHARED, damage=5))
    _link(node_b1, ("NEXT",), _edge_with_child(50, child=KEY_SHARED, damage=5))

    e_a = _edge_with_child(50, child=KEY_A1, damage=5)
    e_b = _edge_with_child(50, child=KEY_B1, damage=8)
    e_c = _edge_with_child(5, child=("c1",), damage=20)

    root = _root_with_edges((("A",), e_a), (("B",), e_b), (("C",), e_c))
    planner = _planner()
    planner._node_store = {KEY_A1: node_a1, KEY_B1: node_b1, KEY_SHARED: shared}
    assert not planner._root_is_stable(root)


def test_best_line_keys_respects_depth_cap_and_terminal():
    keys = [("k", i) for i in range(_ROOT_CONVERGE_MAX_DEPTH + 5)]
    store: dict[tuple, _Node] = {}
    for i, key in enumerate(keys):
        node = _Node(state_key=key)
        if i + 1 < len(keys):
            _link(
                node,
                ("NEXT",),
                _edge_with_child(10, child=keys[i + 1], damage=5),
            )
        store[key] = node

    root_edge = _edge_with_child(10, child=keys[0], damage=5)
    planner = _planner()
    planner._node_store = store
    line = planner._best_line_keys(root_edge)
    assert len(line) == _ROOT_CONVERGE_MAX_DEPTH

    term_key = ("terminal",)
    term_node = _Node(state_key=keys[0])
    _link(
        term_node,
        ("END",),
        _edge_with_child(10, child=term_key, damage=5, leads_to_terminal=True),
    )
    planner._node_store = {keys[0]: term_node}
    line = planner._best_line_keys(root_edge)
    assert term_key in line


def test_root_stable_when_top_two_lines_converge():
    KEY_SHARED = ("shared",)
    KEY_A1 = ("a1",)
    KEY_B1 = ("b1",)

    shared = _Node(state_key=KEY_SHARED)
    node_a1 = _Node(state_key=KEY_A1)
    node_b1 = _Node(state_key=KEY_B1)
    _link(node_a1, ("NEXT",), _edge_with_child(50, child=KEY_SHARED, damage=5))
    _link(node_b1, ("NEXT",), _edge_with_child(50, child=KEY_SHARED, damage=5))

    e_a = _edge_with_child(50, child=KEY_A1, damage=5)
    e_b = _edge_with_child(50, child=KEY_B1, damage=8)
    root = _root_with_edges((("A",), e_a), (("B",), e_b))

    planner = _planner()
    planner._node_store = {KEY_A1: node_a1, KEY_B1: node_b1, KEY_SHARED: shared}
    assert planner._children_converge(e_a, e_b)
    assert planner._root_is_stable(root)


def test_edges_statistically_separable_on_clear_gap():
    e_best = _fill_edge(
        [_make_outcome(dead=False, damage_taken=5, enemy_dmg_dealt=0)] * 50
    )
    e_runner = _fill_edge(
        [_make_outcome(dead=False, damage_taken=30, enemy_dmg_dealt=0)] * 50
    )
    assert _planner()._edges_statistically_separable(e_best, e_runner)


def test_edges_not_statistically_separable_when_cis_overlap():
    e_best = _fill_edge(
        [_make_outcome(dead=False, damage_taken=7, enemy_dmg_dealt=0)] * 25
        + [_make_outcome(dead=False, damage_taken=23, enemy_dmg_dealt=0)] * 25
    )
    e_runner = _fill_edge(
        [_make_outcome(dead=False, damage_taken=10, enemy_dmg_dealt=0)] * 25
        + [_make_outcome(dead=False, damage_taken=26, enemy_dmg_dealt=0)] * 25
    )
    assert not _planner()._edges_statistically_separable(e_best, e_runner)


def test_root_stable_when_top_two_diverge_but_separable():
    KEY_A1, KEY_A2 = ("a1",), ("a2",)
    KEY_B1, KEY_B2 = ("b1",), ("b2",)

    node_a1 = _Node(state_key=KEY_A1)
    node_a2 = _Node(state_key=KEY_A2)
    node_b1 = _Node(state_key=KEY_B1)
    node_b2 = _Node(state_key=KEY_B2)
    _link(node_a1, ("NEXT",), _edge_with_child(50, child=KEY_A2, damage=5))
    _link(node_b1, ("NEXT",), _edge_with_child(50, child=KEY_B2, damage=5))

    e_a = _edge_with_child(50, child=KEY_A1, damage=5)
    e_b = _edge_with_child(50, child=KEY_B1, damage=30)
    root = _root_with_edges((("A",), e_a), (("B",), e_b))

    planner = _planner()
    planner._node_store = {
        KEY_A1: node_a1,
        KEY_A2: node_a2,
        KEY_B1: node_b1,
        KEY_B2: node_b2,
    }
    assert not planner._children_converge(e_a, e_b)
    assert planner._edges_statistically_separable(e_a, e_b)
    assert planner._root_is_stable(root)


def test_root_not_stable_when_top_two_diverge_and_overlap():
    KEY_A1, KEY_A2 = ("a1",), ("a2",)
    KEY_B1, KEY_B2 = ("b1",), ("b2",)

    node_a1 = _Node(state_key=KEY_A1)
    node_a2 = _Node(state_key=KEY_A2)
    node_b1 = _Node(state_key=KEY_B1)
    node_b2 = _Node(state_key=KEY_B2)
    _link(node_a1, ("NEXT",), _edge_with_child(50, child=KEY_A2, damage=5))
    _link(node_b1, ("NEXT",), _edge_with_child(50, child=KEY_B2, damage=5))

    e_a = _fill_edge(
        [_make_outcome(dead=False, damage_taken=7, enemy_dmg_dealt=0)] * 25
        + [_make_outcome(dead=False, damage_taken=23, enemy_dmg_dealt=0)] * 25
    )
    e_b = _fill_edge(
        [_make_outcome(dead=False, damage_taken=10, enemy_dmg_dealt=0)] * 25
        + [_make_outcome(dead=False, damage_taken=26, enemy_dmg_dealt=0)] * 25
    )
    e_a.child_state_key = KEY_A1
    e_b.child_state_key = KEY_B1
    root = _root_with_edges((("A",), e_a), (("B",), e_b))

    planner = _planner()
    planner._node_store = {
        KEY_A1: node_a1,
        KEY_A2: node_a2,
        KEY_B1: node_b1,
        KEY_B2: node_b2,
    }
    assert not planner._children_converge(e_a, e_b)
    assert not planner._edges_statistically_separable(e_a, e_b)
    assert not planner._root_is_stable(root)


def test_root_stable_telemetry_keys_present():
    combat = _make_cultist()
    planner = MCTSPlanner(simulations=50, seed=0, root_stable_early_stop=True)
    planner.act(combat)
    assert "root_stable" in planner.last_stats
    assert "early_stop_reason" in planner.last_stats


def test_root_stable_same_action_as_baseline_cultist():
    combat = _make_cultist(seed=0, enemy_hp=1)
    baseline = MCTSPlanner(simulations=1000, seed=0, root_stable_early_stop=False)
    early = MCTSPlanner(simulations=1000, seed=0, root_stable_early_stop=True)
    assert early.act(combat.clone()) == baseline.act(combat.clone())


@pytest.mark.slow
def test_root_stable_same_action_as_baseline_jaw_worm():
    combat = jaw_worm(0, PlayerState.ironclad_starter())
    baseline = MCTSPlanner(simulations=1000, seed=0, root_stable_early_stop=False)
    early = MCTSPlanner(simulations=1000, seed=0, root_stable_early_stop=True)
    assert early.act(combat.clone()) == baseline.act(combat.clone())
