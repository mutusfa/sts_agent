"""Build coarse per-floor training rows from paired_runs JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

_STARTER_DECK = {"Strike": 5, "Defend": 4, "Bash": 1}


def _add_card(deck: dict[str, int], card: str) -> None:
  deck[card] = deck.get(card, 0) + 1


def _deck_at_floor(picks: list[dict[str, Any]], floor: int) -> dict[str, int]:
  deck = dict(_STARTER_DECK)
  for pick in picks:
    if int(pick.get("floor") or 0) <= floor and pick.get("pick"):
      _add_card(deck, str(pick["pick"]))
  return deck


def load_paired_runs_act_value_rows(path: Path | str) -> pd.DataFrame:
  """Approximate per-floor V(state,floor) rows from paired_runs JSONL.

  Uses reward picks only (no shop/event/upgrade/removal). Missing gold/relics
  beyond starter defaults — coarse signal check only.
  """
  rows: list[dict[str, Any]] = []
  with Path(path).open(encoding="utf-8") as fh:
    for line in fh:
      line = line.strip()
      if not line:
        continue
      record = json.loads(line)
      if record.get("error") or "baseline" not in record:
        continue
      baseline = record["baseline"]
      victory = bool(baseline.get("victory"))
      label = 1 if victory else 0
      picks = record.get("all_card_picks") or []
      encounter_types = baseline.get("encounter_types") or []
      seed = int(record.get("seed") or 0)
      for floor_idx, _room in enumerate(encounter_types, start=1):
        deck = _deck_at_floor(picks, floor_idx)
        rows.append(
            {
                "run_seed": seed,
                "floor": floor_idx,
                "deck_multiset": deck,
                "relics": ["BurningBlood"],
                "potions": [],
                "player_hp": 80,
                "player_max_hp": 80,
                "gold": 99,
                "beat_boss": label,
                "source": "paired_runs_coarse",
            }
        )
  return pd.DataFrame(rows)
