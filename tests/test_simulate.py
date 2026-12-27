"""Tests for the simulate module, focusing on _resolve_enc and room-type inputs."""

from __future__ import annotations

import pytest

from sts_env.run.character import Character

from sts_agent.strategy.simulate import (
    SimDistribution,
    encounter_pools,
    _resolve_enc,
    probe_encounter,
)
from sts_agent.strategy.llm_agent import _format_dist


def _ironclad() -> Character:
    return Character.ironclad()


# ---------------------------------------------------------------------------
# probe_encounter with room-type names (no enc_id)
# ---------------------------------------------------------------------------


class TestProbeEncounterRoomTypes:
    """probe_encounter accepts room-type names and empty enc_ids."""

    def test_monster_room_returns_dist(self):
        """'monster' type with empty enc_id completes without raising."""
        dist = probe_encounter(
            _ironclad(), "monster", "", seed=42,
            max_nodes=50, simulations=50,
        )
        assert isinstance(dist, SimDistribution)
        assert dist.n > 0

    def test_elite_room_returns_dist(self):
        dist = probe_encounter(
            _ironclad(), "elite", "", seed=7,
            max_nodes=50, simulations=50,
        )
        assert isinstance(dist, SimDistribution)

    def test_easy_room_with_empty_id(self):
        dist = probe_encounter(
            _ironclad(), "easy", "", seed=1,
            max_nodes=50, simulations=50,
        )
        assert isinstance(dist, SimDistribution)

    def test_hard_room_with_empty_id(self):
        dist = probe_encounter(
            _ironclad(), "hard", "", seed=1,
            max_nodes=50, simulations=50,
        )
        assert isinstance(dist, SimDistribution)

    def test_explicit_enc_id_unaffected(self):
        """Explicit enc_id still works — _resolve_enc is a passthrough."""
        dist = probe_encounter(
            _ironclad(), "easy", "cultist", seed=42,
            max_nodes=50, simulations=50,
        )
        assert isinstance(dist, SimDistribution)

    def test_probe_monster_room(self):
        dist = probe_encounter(
            _ironclad(), "monster", "", seed=42,
            max_nodes=50, simulations=50,
        )
        assert isinstance(dist, SimDistribution)
        assert dist.n > 0


# ---------------------------------------------------------------------------
# SimDistribution.max_hp_gained fields
# ---------------------------------------------------------------------------


def test_sim_distribution_max_hp_gained_fields_default_zero():
    """SimDistribution defaults max_hp_gained_mean/std to 0."""
    d = SimDistribution(
        mean_score=10.0, std_score=2.0, max_score=15.0,
        n=100, deaths=0, start_hp=80, max_hp=80,
    )
    assert d.max_hp_gained_mean == 0.0
    assert d.max_hp_gained_std == 0.0


def test_sim_distribution_max_hp_gained_spread():
    d = SimDistribution(
        mean_score=10.0, std_score=2.0, max_score=15.0,
        n=100, deaths=0, start_hp=80, max_hp=80,
        max_hp_gained_mean=1.5, max_hp_gained_std=0.3,
    )
    spread = d.max_hp_gained_spread
    assert "1.5" in spread
    assert "0.3" in spread


def test_probe_encounter_max_hp_gained_zero_for_starter_deck():
    """Starter deck has no Feed; all rollouts gain 0 max HP."""
    dist = probe_encounter(
        _ironclad(), "easy", "cultist", seed=0,
        max_nodes=50, simulations=50,
    )
    assert isinstance(dist, SimDistribution)
    assert dist.n > 0
    assert dist.max_hp_gained_mean == 0.0
    assert dist.max_hp_gained_std == 0.0


# ---------------------------------------------------------------------------
# _format_dist output consistency
# ---------------------------------------------------------------------------


def _make_distribution(**kwargs) -> SimDistribution:
    defaults = dict(
        mean_score=20.0, std_score=5.0, max_score=30.0,
        n=100, deaths=0, start_hp=80, max_hp=80,
    )
    defaults.update(kwargs)
    return SimDistribution(**defaults)


class TestFormatDist:
    """_format_dist output consistency."""

    def test_no_status_token(self):
        """Output must not include SURVIVED/DIED."""
        d = _make_distribution()
        out = _format_dist("Baseline (cultist)", d)
        assert "SURVIVED" not in out
        assert "DIED" not in out

    def test_damage_and_hp_consistent(self):
        """final_hp and damage_taken must be derived from the same distribution mean."""
        d = _make_distribution(mean_score=20.0, std_score=5.0, start_hp=80, max_hp=80)
        out = _format_dist("Baseline", d)
        # expected_damage = min(20, 80) = 20; expected_final_hp = 80 - 20 = 60
        assert "damage_taken=20±5" in out
        assert "final_hp=60±5/80" in out

    def test_wounded_character_final_hp_from_current_hp(self):
        """final_hp baseline uses current HP, max_hp shown as denominator."""
        d = _make_distribution(
            mean_score=20.0,
            std_score=5.0,
            start_hp=40,
            max_hp=80,
            mean_damage_alive=7.0,
        )
        out = _format_dist("Baseline", d)
        assert "final_hp=33±5/80" in out

    def test_max_hp_gained_omitted_when_zero(self):
        """max_hp_gained must not appear in output when mean is 0."""
        d = _make_distribution(max_hp_gained_mean=0.0, max_hp_gained_std=0.0)
        out = _format_dist("Baseline", d)
        assert "max_hp_gained" not in out

    def test_max_hp_gained_shown_when_nonzero(self):
        """max_hp_gained spread appears when mean > 0."""
        d = _make_distribution(max_hp_gained_mean=1.2, max_hp_gained_std=0.4)
        out = _format_dist("Baseline", d)
        assert "max_hp_gained=1.2±0.4" in out
