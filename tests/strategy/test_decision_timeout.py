"""Wall-clock decision budgets for SimStrategyAgent probes."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from sts_env.run.character import Character

from sts_agent.strategy.probe_data import check_decision_budget, decision_budget
from sts_agent.strategy.sim_agent import SimStrategyAgent


def test_decision_budget_raises_after_timeout():
    with decision_budget(0.01):
        time.sleep(0.02)
        with pytest.raises(TimeoutError, match="Decision budget"):
            check_decision_budget()


def test_pick_card_falls_back_when_decision_budget_exhausted():
    agent = SimStrategyAgent(sim_nodes=50, sim_sims=50, timeout_seconds=0, seed=0)
    character = Character(
        player_hp=80,
        player_max_hp=80,
        deck=["Strike"] * 5 + ["Defend"] * 4 + ["Bash"],
    )
    upcoming = [("monster", "jaw_worm"), ("monster", "cultist")]

    with patch.object(
        agent,
        "_pick_by_rarity",
        wraps=agent._pick_by_rarity,
    ) as rarity_pick:
        pick = agent.pick_card(
            character,
            ["Strike", "Inflame"],
            upcoming,
            seed=0,
        )

    rarity_pick.assert_called_once()
    assert pick == "Inflame"


def test_pick_branch_falls_back_to_random_option_on_timeout():
    from tests.test_path_picking import _make_simple_map

    agent = SimStrategyAgent(sim_nodes=50, sim_sims=50, timeout_seconds=0, seed=0)
    sts_map = _make_simple_map()
    character = Character(
        player_hp=80,
        player_max_hp=80,
        deck=["Strike"] * 5 + ["Defend"] * 4 + ["Bash"],
    )
    agent.begin_map_run(sts_map, seed=0)

    coord = agent.pick_branch(sts_map, character, current=None, seed=0)
    floor0 = sts_map.nodes.get(0, [])
    valid = {(0, n.x) for n in floor0 if n.edges}
    assert coord in valid
