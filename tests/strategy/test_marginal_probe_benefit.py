"""Unit tests for marginal potion probe benefit (death-progress conversion)."""

from __future__ import annotations

import pytest

from sts_agent.strategy.simulate import (
    SimDistribution,
    _death_progress_benefit,
    marginal_probe_benefit,
)


def _dist(
    *,
    start_hp: int = 80,
    deaths: int = 100,
    n: int = 100,
    mean_damage_alive: float = float("nan"),
    mean_enemy_dmg_dead: float = float("nan"),
    mean_turns_dead: float = float("nan"),
    mean_damage_taken_dead: float = float("nan"),
) -> SimDistribution:
    return SimDistribution(
        mean_score=float("nan"),
        std_score=0.0,
        max_score=float("nan"),
        n=n,
        deaths=deaths,
        start_hp=start_hp,
        max_hp=80,
        mean_damage_alive=mean_damage_alive,
        mean_enemy_dmg_dead=mean_enemy_dmg_dead,
        mean_turns_dead=mean_turns_dead,
        mean_damage_taken_dead=mean_damage_taken_dead,
    )


def test_death_progress_benefit_turn_conversion():
    """Extra enemy dmg priced as turn-equivalents × avg player dmg/turn."""
    without = _dist(
        mean_enemy_dmg_dead=100.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    with_ = _dist(
        mean_enemy_dmg_dead=150.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    # turns_worth = 50 / 10 = 5; benefit = 5 * 8 = 40
    assert _death_progress_benefit(without, with_) == pytest.approx(40.0)


def test_death_progress_benefit_no_extra_enemy_damage():
    without = _dist(
        mean_enemy_dmg_dead=100.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    with_ = _dist(
        mean_enemy_dmg_dead=90.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    assert _death_progress_benefit(without, with_) == 0.0


def test_death_progress_benefit_zero_turns():
    without = _dist(
        mean_enemy_dmg_dead=100.0,
        mean_turns_dead=0.0,
        mean_damage_taken_dead=80.0,
    )
    with_ = _dist(
        mean_enemy_dmg_dead=150.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    assert _death_progress_benefit(without, with_) == 0.0


def test_marginal_probe_benefit_survival_term():
    """50% death rate improvement should contribute via survival term."""
    without = _dist(deaths=100, n=100, start_hp=80)
    with_ = _dist(deaths=50, n=100, start_hp=80, mean_damage_alive=40.0)
    benefit = marginal_probe_benefit(without, with_)
    assert benefit >= 40.0  # survival 0.5*80=40 plus possible damage delta


def test_marginal_probe_benefit_death_progress_when_both_die():
    without = _dist(
        deaths=100,
        n=100,
        start_hp=80,
        mean_enemy_dmg_dead=100.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    with_ = _dist(
        deaths=100,
        n=100,
        start_hp=80,
        mean_enemy_dmg_dead=150.0,
        mean_turns_dead=10.0,
        mean_damage_taken_dead=80.0,
    )
    assert marginal_probe_benefit(without, with_) == pytest.approx(40.0)


def test_marginal_probe_benefit_never_negative():
    without = _dist(deaths=50, n=100, mean_damage_alive=20.0)
    with_ = _dist(deaths=100, n=100)
    assert marginal_probe_benefit(without, with_) == 0.0
