"""Diagnostic tests for potion virtual-cost evaluation.

These tests isolate whether evaluate_potions produces meaningful costs and
whether an empty deck (as passed by _RunAgentAdapter today) zeroes them out.

Confirmed findings (diagnostic run):
- evaluate_potions IS called during runs when MCTSPlanner has potions (see test_run_potion_injection)
- deck=[] yields zero costs; real starter deck can produce positive costs on jaw_worm
- Default boss/elite pool probes at low budget may still return 0 even with a real deck
- MCTS exposes USE_POTION actions and consumes potions when tactically useful
- Rollouts skip potions with positive virtual cost; high cost suppresses non-critical use
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from sts_env.run.character import Character

from sts_agent.strategy.evaluate_potions import (
    FAIRY_VIRTUAL_COST_FACTOR,
    _eval_single,
    _select_targets,
    evaluate_potions,
)
from sts_agent.strategy.simulate import SimDistribution


def _ironclad_with_potion(potion_id: str = "BlockPotion") -> Character:
    char = Character.ironclad()
    char.potions = [potion_id]
    return char


# ---------------------------------------------------------------------------
# Target selection (fast)
# ---------------------------------------------------------------------------


def test_select_targets_fallback_when_upcoming_empty():
    """Empty path falls back to generic boss@10 + elite@5 targets."""
    targets = _select_targets([], None)
    assert ("boss", "", 10) in targets
    assert ("elite", "", 5) in targets


def test_fairy_has_fixed_cost_without_probes():
    """FairyPotion gets 0.6 * max_hp with no MCTS probes."""
    char = Character.ironclad()
    char.potions = ["FairyPotion"]

    with patch("sts_agent.strategy.evaluate_potions.probe_encounter") as mock_probe:
        costs = evaluate_potions(char, [], seed=0)

    mock_probe.assert_not_called()
    assert costs["FairyPotion"] == pytest.approx(
        FAIRY_VIRTUAL_COST_FACTOR * char.player_max_hp
    )


# ---------------------------------------------------------------------------
# WITH vs WITHOUT savings (moderate probe budget)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_eval_single_not_in_bag(monkeypatch):
    """Shop scenario: evaluate a shelf potion not yet in the bag."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 100
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 500
    )

    char = Character.ironclad()
    char.potions = ["SteroidPotion"]
    targets = [("easy", "jaw_worm", 1)]

    saving = _eval_single(char, "BlockPotion", targets, seed=42)
    assert saving > 0.0, (
        "BlockPotion should save HP when evaluated in isolation (shop buy); "
        f"got saving={saving}"
    )


@pytest.mark.slow
def test_eval_single_full_bag_incoming(monkeypatch):
    """Discard scenario: evaluate incoming potion when bag is full — must not crash."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 100
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 500
    )

    char = Character.ironclad()
    char.potions = ["SteroidPotion", "BloodPotion", "FearPotion"]
    targets = [("easy", "jaw_worm", 1)]

    saving = _eval_single(char, "BlockPotion", targets, seed=42)
    assert isinstance(saving, float)


@pytest.mark.slow
def test_with_vs_without_potion_shows_savings(monkeypatch):
    """BlockPotion must save HP on jaw_worm when the character has a real deck."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 100
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 500
    )

    char = _ironclad_with_potion()
    targets = [("easy", "jaw_worm", 1)]

    saving = _eval_single(char, "BlockPotion", targets, seed=42)
    assert saving > 0.0, (
        "BlockPotion should save HP vs jaw_worm with starter deck; "
        f"got saving={saving}"
    )


# ---------------------------------------------------------------------------
# Empty deck vs starter deck (diagnoses run.py deck=[] bug)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_empty_deck_yields_zero_cost(monkeypatch):
    """deck=[] (as run.py passes today) yields zero virtual cost — documents the bug."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 100
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 500
    )

    char = Character(
        player_hp=80,
        player_max_hp=80,
        deck=[],
        potions=["BlockPotion"],
    )
    costs = evaluate_potions(char, [], seed=42)
    assert costs["BlockPotion"] == 0.0, (
        "Empty deck should yield zero cost today; if this fails, run.py bug may be fixed"
    )


@pytest.mark.slow
def test_starter_deck_block_potion_cost_positive(monkeypatch):
    """Ironclad starter deck + BlockPotion should produce positive cost on a known target."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 100
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 500
    )
    # Default boss/elite pool probes are noisy at low budget; pin to jaw_worm where
    # BlockPotion savings are reliably detectable (see test_with_vs_without_potion_shows_savings).
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._select_targets",
        lambda upcoming, possible: [("easy", "jaw_worm", 1)],
    )

    char = _ironclad_with_potion()
    costs = evaluate_potions(char, [], seed=42)
    assert costs["BlockPotion"] > 0.0, (
        f"Expected positive BlockPotion cost with starter deck on jaw_worm, "
        f"got {costs['BlockPotion']}"
    )


def test_evaluate_potions_probes_do_not_pass_potion_costs(monkeypatch):
    """Internal WITH/WITHOUT probes must stay cost-free."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 10
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 50
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._select_targets",
        lambda upcoming, possible: [("easy", "jaw_worm", 1)],
    )

    char = _ironclad_with_potion()
    with patch("sts_agent.strategy.evaluate_potions.probe_encounter") as mock_probe:
        mock_probe.return_value = SimDistribution(
            mean_score=10.0,
            std_score=0.0,
            max_score=10.0,
            n=10,
            deaths=0,
            start_hp=80,
            max_hp=80,
            mean_damage_alive=10.0,
        )
        evaluate_potions(char, [], seed=42)

    for call in mock_probe.call_args_list:
        assert call.kwargs.get("potion_costs") in (None, {})


def test_without_baseline_probed_once_per_target():
    """Empty-bag baseline should be cached once per target across potions."""
    char = Character.ironclad()
    char.potions = ["BlockPotion", "SteroidPotion"]
    targets = [("easy", "jaw_worm", 1), ("easy", "cultist", 2)]

    fake = SimDistribution(
        mean_score=10.0,
        std_score=0.0,
        max_score=10.0,
        n=100,
        deaths=0,
        start_hp=80,
        max_hp=80,
        mean_damage_alive=10.0,
    )

    with patch(
        "sts_agent.strategy.evaluate_potions._probe_without_baseline",
        return_value=fake,
    ) as mock_without:
        with patch(
            "sts_agent.strategy.evaluate_potions._probe_with_potion",
            return_value=fake,
        ):
            evaluate_potions(char, [], seed=0)

    assert mock_without.call_count == 2


@pytest.mark.slow
def test_flex_potion_positive_cost_vs_gremlin_nob(monkeypatch):
    """SteroidPotion should have non-zero cost vs elite even when real-HP probes die."""
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_SIMULATIONS", 200
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._PROBE_MAX_NODES", 1000
    )
    monkeypatch.setattr(
        "sts_agent.strategy.evaluate_potions._select_targets",
        lambda upcoming, possible: [("elite", "Gremlin Nob", 1)],
    )

    char = Character.ironclad()
    char.potions = ["SteroidPotion"]
    costs = evaluate_potions(char, [], seed=42)
    assert costs["SteroidPotion"] > 0.0, (
        f"SteroidPotion should have positive virtual cost vs Gremlin Nob; "
        f"got {costs['SteroidPotion']}"
    )
