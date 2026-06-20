"""Diagnostic tests for _RunAgentAdapter potion-cost injection during runs.

Confirmed findings:
- evaluate_potions IS invoked on each combat with potions (MCTSPlanner only)
- evaluate_potions receives the combat deck (reconstructed from piles)
- TreeSearchPlanner skips injection entirely
- Costs are re-evaluated before every combat that has potions
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from sts_env.combat import Combat
from sts_env.run.builder import build_combat
from sts_env.run.character import Character
from sts_env.run.map import MapNode, RoomType, StSMap

from sts_agent.battle.mcts import MCTSPlanner
from sts_agent.battle.tree_search import TreeSearchPlanner
from sts_agent.run import _RunAgentAdapter
from sts_agent.strategy.base import BaseStrategyAgent


def _combat_with_potion() -> Combat:
    char = Character(potions=["BlockPotion"])
    return build_combat("easy", "cultist", 0, character=char)


def _make_map_with_elite() -> StSMap:
    """Two-floor map: monster then elite."""
    nodes = {
        0: [MapNode(floor=0, x=0, room_type=RoomType.MONSTER, edges=[(1, 0)])],
        1: [MapNode(floor=1, x=0, room_type=RoomType.ELITE, edges=[])],
    }
    return StSMap(nodes=nodes, seed=0)


# ---------------------------------------------------------------------------
# Injection gates
# ---------------------------------------------------------------------------


def test_injects_potion_costs_on_first_combat_with_potions():
    """First combat with potions should populate MCTSPlanner.potion_costs."""
    planner = MCTSPlanner(simulations=1)
    strategy = BaseStrategyAgent(seed=0)
    adapter = _RunAgentAdapter(planner, strategy)
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0) as mock_battle:
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions",
            return_value={"BlockPotion": 5.0},
        ) as mock_eval:
            adapter.run_battle(combat)

    mock_eval.assert_called_once()
    assert planner.potion_costs == {"BlockPotion": 5.0}
    mock_battle.assert_called_once()


def test_skips_injection_when_no_potions():
    """Empty potion bag should not call evaluate_potions."""
    planner = MCTSPlanner(simulations=1)
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = build_combat("easy", "cultist", 0, character=Character())

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions"
        ) as mock_eval:
            adapter.run_battle(combat)

    mock_eval.assert_not_called()
    assert planner.potion_costs == {}


def test_reevaluates_potion_costs_on_each_combat_with_potions():
    """Each combat with potions should re-run evaluate_potions."""
    planner = MCTSPlanner(simulations=1, potion_costs={"BlockPotion": 1.0})
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions",
            side_effect=[{"BlockPotion": 5.0}, {"BlockPotion": 8.0}],
        ) as mock_eval:
            adapter.run_battle(combat)
            adapter.run_battle(combat)

    assert mock_eval.call_count == 2
    assert planner.potion_costs == {"BlockPotion": 8.0}


def test_clears_potion_costs_when_bag_empty():
    """Combat with no potions should clear stale planner.potion_costs."""
    planner = MCTSPlanner(simulations=1, potion_costs={"BlockPotion": 5.0})
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = build_combat("easy", "cultist", 0, character=Character())

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions"
        ) as mock_eval:
            adapter.run_battle(combat)

    mock_eval.assert_not_called()
    assert planner.potion_costs == {}


def test_new_potion_gets_cost_on_later_combat():
    """A potion picked up mid-run must appear in a later evaluate_potions call."""
    planner = MCTSPlanner(simulations=1)
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat_one = _combat_with_potion()
    combat_two = build_combat(
        "easy",
        "cultist",
        0,
        character=Character(potions=["BlockPotion", "StrengthPotion"]),
    )

    captured_potions: list[list[str]] = []

    def _capture(char, upcoming, seed, **kwargs):
        captured_potions.append(list(char.potions))
        if len(char.potions) == 1:
            return {"BlockPotion": 5.0}
        return {"BlockPotion": 5.0, "StrengthPotion": 3.0}

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions",
            side_effect=_capture,
        ) as mock_eval:
            adapter.run_battle(combat_one)
            adapter.run_battle(combat_two)

    assert mock_eval.call_count == 2
    assert captured_potions == [["BlockPotion"], ["BlockPotion", "StrengthPotion"]]
    assert planner.potion_costs == {"BlockPotion": 5.0, "StrengthPotion": 3.0}


def test_skips_injection_for_tree_search_planner():
    """TreeSearchPlanner has no potion_costs attr — no injection attempted."""
    planner = TreeSearchPlanner(max_nodes=10)
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = _combat_with_potion()

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions"
        ) as mock_eval:
            adapter.run_battle(combat)

    mock_eval.assert_not_called()
    assert not hasattr(planner, "potion_costs")


def test_evaluate_potions_receives_combat_deck():
    """evaluate_potions receives the combat deck reconstructed from piles."""
    planner = MCTSPlanner(simulations=1)
    adapter = _RunAgentAdapter(planner, BaseStrategyAgent(seed=0))
    combat = _combat_with_potion()

    captured_char: list[Character] = []

    def _capture(char, upcoming, seed, **kwargs):
        captured_char.append(char)
        return {"BlockPotion": 5.0}

    with patch("sts_agent.run._run_battle", return_value=0):
        with patch(
            "sts_agent.strategy.evaluate_potions.evaluate_potions",
            side_effect=_capture,
        ):
            adapter.run_battle(combat)

    assert len(captured_char) == 1
    assert captured_char[0].deck, "evaluate_potions should receive the combat deck"
    assert "Strike" in captured_char[0].deck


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
