#!/usr/bin/env python3
"""Estimate average potion value per potion type by running evaluate_potions()
on real character states mined from MLflow probe artifacts.

For each character state:
  - Inject each potion type one-at-a-time into an empty bag
  - Run evaluate_potions() which probes WITH [potion] vs WITHOUT [] vs boss+elite
  - Record the virtual cost (= marginal HP saved)

Output: per-potion-type mean/median/std of virtual cost across many contexts.
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Must set env before importing agent code
os.environ["MLFLOW_ENABLE_TRACKING"] = "false"
os.environ.setdefault("MLFLOW_ENABLE_TRACE", "false")

from sts_env.run.character import Character
from sts_agent.strategy.evaluate_potions import evaluate_potions
from sts_agent.strategy.simulate import SimDistribution

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger(__name__)

# All potion types that can appear in Ironclad's bag
POTION_TYPES = [
    "AttackPotion", "BlockPotion", "BloodPotion", "DexterityPotion",
    "EnergyPotion", "ExplosivePotion", "FearPotion", "FirePotion",
    "FlexPotion", "HeartOfIron", "PowerPotion", "SkillPotion",
    "SpeedPotion", "SteroidPotion", "StrengthPotion", "SwiftPotion",
    "FairyInABottle",
]

MLRUNS_DIR = Path("mlruns/11")
OUTPUT = Path("data/potion_values.json")


def load_character_states(limit: int = 200) -> list[dict]:
    """Load character states from MLflow probe artifacts, preferring diverse floors."""
    states = []
    for run_dir in sorted(os.listdir(MLRUNS_DIR)):
        probe_dir = MLRUNS_DIR / run_dir / "artifacts" / "probe_data"
        if not probe_dir.is_dir():
            continue
        for f in os.listdir(probe_dir):
            if not f.endswith(".json"):
                continue
            data = json.load(open(probe_dir / f))
            cs = data.get("character_state", {})
            upcoming = data.get("upcoming_encounters", [])
            if not cs or not upcoming:
                continue
            states.append({
                "character_state": cs,
                "upcoming": [tuple(u) for u in upcoming],
                "run": run_dir[:12],
            })
            if len(states) >= limit:
                break
        if len(states) >= limit:
            break
    return states


def reconstruct_character(cs: dict) -> Character:
    """Build a Character from saved state."""
    return Character(
        deck=list(cs.get("deck", [])),
        player_hp=cs.get("player_hp", 80),
        player_max_hp=cs.get("player_max_hp", 80),
        potions=[],
        max_potion_slots=cs.get("max_potion_slots", 3),
        relics=list(cs.get("relics", [])),
        gold=cs.get("gold", 99),
        floor=cs.get("floor", 0),
        map_x=cs.get("map_x"),
        seen_events=list(cs.get("seen_events", [])),
    )


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200

    print(f"Loading character states from MLflow (limit={limit})...")
    states = load_character_states(limit)
    print(f"Loaded {len(states)} character states")

    # Group by floor for diversity
    floor_counts = defaultdict(int)
    for s in states:
        floor_counts[s["character_state"]["floor"]] += 1
    print(f"Floor distribution: {dict(sorted(floor_counts.items()))}")

    results = defaultdict(list)  # potion_type -> list of virtual costs
    errors = 0
    evaluated = 0

    for i, state in enumerate(states):
        cs = state["character_state"]
        upcoming = state["upcoming"]
        char = reconstruct_character(cs)

        for potion in POTION_TYPES:
            try:
                char.potions = [potion]
                detail = {}
                costs = evaluate_potions(
                    char,
                    upcoming,
                    seed=cs["floor"] * 1000 + hash(potion) % 1000,
                    detail_out=detail,
                )
                cost = costs.get(potion, 0.0)
                results[potion].append({
                    "cost": cost,
                    "floor": cs["floor"],
                    "hp": cs["player_hp"],
                    "max_hp": cs["player_max_hp"],
                    "deck_size": len(cs.get("deck", [])),
                })
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  ERROR {potion} @ floor {cs['floor']}: {e}")

        evaluated += 1
        if (i + 1) % 10 == 0:
            print(f"  Evaluated {i + 1}/{len(states)} states ({errors} errors)")

    # Aggregate
    print(f"\n{'='*70}")
    print(f"POTION VALUE ESTIMATES ({evaluated} character states)")
    print(f"{'='*70}")
    print(f"{'Potion':<25} {'N':>4} {'Mean':>8} {'Median':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
    print("-" * 70)

    summary = {}
    for potion in POTION_TYPES:
        costs = [r["cost"] for r in results[potion]]
        if not costs:
            continue
        m = statistics.mean(costs)
        med = statistics.median(costs)
        std = statistics.stdev(costs) if len(costs) > 1 else 0
        mn = min(costs)
        mx = max(costs)
        summary[potion] = {
            "n": len(costs),
            "mean": round(m, 2),
            "median": round(med, 2),
            "std": round(std, 2),
            "min": round(mn, 2),
            "max": round(mx, 2),
        }
        print(f"{potion:<25} {len(costs):>4} {m:>8.2f} {med:>8.2f} {std:>8.2f} {mn:>8.2f} {mx:>8.2f}")

    # Suggested static costs (use median — robust to outliers)
    print(f"\n{'='*70}")
    print("SUGGESTED STATIC COSTS (median values):")
    print(f"{'='*70}")
    static_costs = {p: summary[p]["median"] for p in sorted(summary)}
    print(json.dumps(static_costs, indent=2))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump({"summary": summary, "static_costs": static_costs}, f, indent=2)
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
