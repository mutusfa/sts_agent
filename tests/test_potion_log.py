"""Tests for per-potion lifecycle tracking and formatting."""

from __future__ import annotations

from sts_env.run.orchestrator import PotionRecord

from sts_agent.run import _PotionTracker, format_potion_log, _format_potion_log
from sts_env.run.orchestrator import RunResult


def test_tracker_gain_then_spend():
    tracker = _PotionTracker()
    tracker.begin_floor(5, [])
    tracker.end_floor(["BloodPotion"])

    tracker.begin_floor(6, ["BloodPotion"])
    tracker.record_spent(["BloodPotion"])
    tracker.end_floor([])

    assert tracker.entries == [
        PotionRecord("BloodPotion", gained_floor=5, spent_floor=6),
    ]


def test_tracker_unused_potion():
    tracker = _PotionTracker()
    tracker.begin_floor(3, [])
    tracker.end_floor(["BlockPotion"])

    assert tracker.entries == [PotionRecord("BlockPotion", gained_floor=3)]
    assert tracker.entries[0].spent_floor is None


def test_format_potion_log():
    result = RunResult(
        victory=True,
        floors_cleared=1,
        total_floors=1,
        final_hp=80,
        max_hp=80,
        damage_taken_total=0,
        max_hp_gained_total=0,
        potion_log=[
            PotionRecord("BloodPotion", gained_floor=5, spent_floor=6),
            PotionRecord("StrengthPotion", gained_floor=13),
        ],
    )
    text = format_potion_log(result)
    assert "BloodPotion: gained floor 5, spent floor 6" in text
    assert "StrengthPotion: gained floor 13, unused" in text


def test_format_empty():
    assert _format_potion_log([]) == "none"
