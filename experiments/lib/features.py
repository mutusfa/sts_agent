"""Feature engineering for deck / relic / potion / encounter state."""

from __future__ import annotations

import json
from typing import Any

import numpy as np


def _deck_multiset(state: dict[str, Any]) -> dict[str, int]:
  raw = state.get("deck_multiset")
  if isinstance(raw, dict):
    return {str(k): int(v) for k, v in raw.items()}
  if isinstance(raw, str):
    return {str(k): int(v) for k, v in json.loads(raw).items()}
  deck = state.get("deck")
  if isinstance(deck, list):
    counts: dict[str, int] = {}
    for card in deck:
      counts[str(card)] = counts.get(str(card), 0) + 1
    return counts
  return {}


def character_state_to_row(
    state: dict[str, Any],
    *,
    encounter_id: str | None = None,
    floor: int | None = None,
) -> dict[str, float | int | str | None]:
  """Scalar summary features from a character snapshot."""
  deck = _deck_multiset(state)
  relics = list(state.get("relics") or [])
  potions = list(state.get("potions") or [])
  hp = int(state.get("player_hp") or 0)
  max_hp = int(state.get("player_max_hp") or max(hp, 1))
  gold = int(state.get("gold") or 0)
  floor_val = floor if floor is not None else state.get("floor")
  return {
      "hp_frac": hp / max_hp if max_hp else 0.0,
      "gold": gold,
      "floor": int(floor_val or 0),
      "deck_size": int(sum(deck.values())),
      "relic_count": len(relics),
      "potion_count": len(potions),
      "encounter_id": encounter_id or "",
  }


class FeatureBuilder:
  """Multiset + multi-hot encoder with stable column order."""

  def __init__(self) -> None:
    self._cards: list[str] = []
    self._relics: list[str] = []
    self._potions: list[str] = []
    self._encounters: list[str] = []
    self._fitted = False

  def fit(self, states: list[dict[str, Any]]) -> FeatureBuilder:
    cards: set[str] = set()
    relics: set[str] = set()
    potions: set[str] = set()
    for state in states:
      cards.update(_deck_multiset(state))
      relics.update(str(r) for r in (state.get("relics") or []))
      potions.update(str(p) for p in (state.get("potions") or []))
    self._cards = sorted(cards)
    self._relics = sorted(relics)
    self._potions = sorted(potions)
    self._encounters = []
    self._fitted = True
    return self

  def fit_encounters(self, encounter_ids: list[str]) -> FeatureBuilder:
    self._encounters = sorted({e for e in encounter_ids if e})
    return self

  def _ensure_encounters(self, encounter_ids: list[str | None]) -> None:
    unseen = {e for e in encounter_ids if e and e not in self._encounters}
    if unseen:
      self._encounters = sorted(set(self._encounters) | unseen)

  @property
  def columns(self) -> list[str]:
    cols = ["hp_frac", "gold", "floor", "deck_size", "relic_count", "potion_count"]
    cols.extend(self._cards)
    cols.extend(f"relic_{r}" for r in self._relics)
    cols.extend(f"potion_{p}" for p in self._potions)
    cols.extend(f"encounter_{e}" for e in self._encounters)
    return cols

  def transform(
      self,
      states: list[dict[str, Any]],
      *,
      encounter_ids: list[str | None] | None = None,
      floors: list[int | None] | None = None,
  ) -> tuple[np.ndarray, list[str]]:
    if not self._fitted:
      raise RuntimeError("FeatureBuilder.fit() must be called first")
    encounter_ids = encounter_ids or [None] * len(states)
    floors = floors or [None] * len(states)
    self._ensure_encounters(encounter_ids)
    columns = self.columns
    col_index = {name: idx for idx, name in enumerate(columns)}
    matrix = np.zeros((len(states), len(columns)), dtype=np.float32)
    for row_idx, (state, enc_id, floor) in enumerate(
        zip(states, encounter_ids, floors, strict=True)
    ):
      scalars = character_state_to_row(
          state, encounter_id=enc_id, floor=floor
      )
      for key in ("hp_frac", "gold", "floor", "deck_size", "relic_count", "potion_count"):
        matrix[row_idx, col_index[key]] = float(scalars[key])  # type: ignore[arg-type]
      for card, count in _deck_multiset(state).items():
        if card in col_index:
          matrix[row_idx, col_index[card]] = float(count)
      for relic in state.get("relics") or []:
        key = f"relic_{relic}"
        if key in col_index:
          matrix[row_idx, col_index[key]] = 1.0
      for potion in state.get("potions") or []:
        key = f"potion_{potion}"
        if key in col_index:
          matrix[row_idx, col_index[key]] = 1.0
      if enc_id:
        key = f"encounter_{enc_id}"
        if key in col_index:
          matrix[row_idx, col_index[key]] = 1.0
    return matrix, columns
