"""Diagnostic tests for _RunAgentAdapter potion-cost injection during runs."""

from __future__ import annotations

from unittest.mock import patch

from sts_env.run.builder import build_combat
from sts_env.run.character import Character
from sts_env.run.map import MapNode, RoomType, StSMap

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.battle.tree_search import TreeSearchPlanner
from sts_agent.run import _RunAgentAdapter
from sts_agent.strategy.base import BaseStrategyAgent
from sts_agent.strategy.sim_agent import SimStrategyAgent


def _combat_with_potion() -> object:
    char = Character(potions=["BlockPotion"])
    return build_combat("easy", "cultist", 0, character=char)


def _make_map_with_elite() -> StSMap:
    """Two-floor map: monster then elite."""
    nodes = {
        0: [MapNode(floor=0, x=0, room_type=RoomType.MONSTER, edges=[(1, 0)])],
        1: [MapNode(floor=1, x=0, room_type=RoomType.ELITE, edges=[])],
    }
    return StSMap(nodes=nodes, seed=0)


def test_combat_reuses_strategy_costs_when_bag_matches():
    """Matching bag should reuse cached strategy costs without re-evaluating."""
    planner = MCTSPlanner(simulations=1)
    strategy = SimStrategyAgent(seed=0)
    strategy._set_probe_potion_costs({"BlockPotion": 5.0}, ("BlockPotion",))
    adapter = _RunAgentAdapter(planner, strategy)
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch.object(
            BaseStrategyAgent,
            "resolve_potion_costs",
        ) as mock_resolve:
            adapter.run_battle(combat)

    mock_resolve.assert_not_called()
    assert planner.potion_costs == {"BlockPotion": 5.0}


def test_combat_refreshes_when_bag_stale():
    """Bag mismatch (e.g. event potion gain) should refresh costs once."""
    planner = MCTSPlanner(simulations=1)
    strategy = SimStrategyAgent(seed=0)
    strategy._set_probe_potion_costs({"BlockPotion": 5.0}, ("BlockPotion",))
    adapter = _RunAgentAdapter(planner, strategy)
    combat = build_combat(
        "easy",
        "cultist",
        0,
        character=Character(potions=["BlockPotion", "StrengthPotion"]),
    )

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch.object(
            BaseStrategyAgent,
            "resolve_potion_costs",
            return_value={"BlockPotion": 5.0, "StrengthPotion": 3.0},
        ) as mock_resolve:
            adapter.run_battle(combat)

    mock_resolve.assert_called_once()
    assert planner.potion_costs == {
        "BlockPotion": 5.0,
        "StrengthPotion": 3.0,
    }
    assert strategy._probe_potion_costs == {
        "BlockPotion": 5.0,
        "StrengthPotion": 3.0,
    }


def test_combat_refreshes_when_no_prior_strategy_eval():
    """First combat before any probed decision should resolve costs."""
    planner = MCTSPlanner(simulations=1)
    strategy = SimStrategyAgent(seed=0)
    adapter = _RunAgentAdapter(planner, strategy)
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch.object(
            BaseStrategyAgent,
            "resolve_potion_costs",
            return_value={"BlockPotion": 5.0},
        ) as mock_resolve:
            adapter.run_battle(combat)

    mock_resolve.assert_called_once()
    assert planner.potion_costs == {"BlockPotion": 5.0}


def test_skips_injection_when_no_potions():
    """Empty potion bag should not call resolve_potion_costs."""
    planner = MCTSPlanner(simulations=1)
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = build_combat("easy", "cultist", 0, character=Character())

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch.object(
            BaseStrategyAgent,
            "resolve_potion_costs",
        ) as mock_resolve:
            adapter.run_battle(combat)

    mock_resolve.assert_not_called()
    assert planner.potion_costs == {}


def test_clears_potion_costs_when_bag_empty():
    """Combat with no potions should clear stale planner.potion_costs."""
    planner = MCTSPlanner(simulations=1, potion_costs={"BlockPotion": 5.0})
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = build_combat("easy", "cultist", 0, character=Character())

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch.object(
            BaseStrategyAgent,
            "resolve_potion_costs",
        ) as mock_resolve:
            adapter.run_battle(combat)

    mock_resolve.assert_not_called()
    assert planner.potion_costs == {}


def test_skips_injection_for_tree_search_planner():
    """TreeSearchPlanner has no potion_costs attr — no injection attempted."""
    planner = TreeSearchPlanner(max_nodes=10)
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch.object(
            BaseStrategyAgent,
            "resolve_potion_costs",
        ) as mock_resolve:
            adapter.run_battle(combat)

    mock_resolve.assert_not_called()
    assert not hasattr(planner, "potion_costs")


def test_static_potion_costs_bypass_dynamic_eval():
    """Static costs should filter to held potions without calling evaluate_potions."""
    planner = MCTSPlanner(simulations=1)
    strategy = SimStrategyAgent(seed=0)
    strategy.static_potion_costs = {
        "BlockPotion": 5.0,
        "StrengthPotion": 9.0,
    }
    adapter = _RunAgentAdapter(planner, strategy)
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions",
        ) as mock_eval:
            adapter.run_battle(combat)

    mock_eval.assert_not_called()
    assert planner.potion_costs == {"BlockPotion": 5.0}


def test_upcoming_encounters_populated_after_map_steps():
    """After map steps, _upcoming_encounters includes room types from the path."""
    planner = MCTSPlanner(simulations=1)
    strategy = BaseStrategyAgent(seed=0)
    adapter = _RunAgentAdapter(planner, strategy)
    sts_map = _make_map_with_elite()
    character = Character.ironclad()

    adapter.begin_map_run(sts_map, seed=0)
    adapter.on_map_step((0, 0))

    upcoming = adapter._upcoming_encounters()
    room_types = [rt for rt, _ in upcoming]
    assert "elite" in room_types
