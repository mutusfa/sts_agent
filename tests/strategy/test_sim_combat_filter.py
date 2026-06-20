"""Tests for combat-only encounter filtering in SimStrategyAgent."""

from sts_agent.strategy.sim_agent import _combat_encounters_only


def test_filters_non_combat_room_types():
    upcoming = [
        ("monster", ""),
        ("event", ""),
        ("elite", "Gremlin Nob"),
        ("shop", ""),
        ("rest", ""),
    ]
    filtered = _combat_encounters_only(upcoming)
    assert filtered == [("monster", ""), ("elite", "Gremlin Nob")]
