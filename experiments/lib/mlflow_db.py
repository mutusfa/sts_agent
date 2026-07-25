"""Error-tolerant loader for MLflow floor spans in data_collection_traces.db."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


def _parse_json_field(value: Any, default: Any) -> Any:
  if value is None:
    return default
  if isinstance(value, (dict, list)):
    return value
  if isinstance(value, str):
    text = value.strip()
    if not text:
      return default
    try:
      return json.loads(text)
    except json.JSONDecodeError:
      return default
  return default


def _strip_quotes(value: Any) -> str | None:
  if value is None:
    return None
  text = str(value).strip()
  if text.startswith('"') and text.endswith('"'):
    text = text[1:-1]
  return text or None


def _comma_list(value: Any) -> list[str]:
  text = _strip_quotes(value)
  if not text:
    return []
  return [part.strip() for part in text.split(",") if part.strip()]


_COMBAT_ROOMS = frozenset({"monster", "elite", "boss"})


def _parse_bool(value: Any) -> bool | None:
  if value is None:
    return None
  if isinstance(value, bool):
    return value
  text = str(value).strip().lower()
  if text in ("true", "1"):
    return True
  if text in ("false", "0"):
    return False
  return None


def _hp_delta_from_changes(changes: list[dict[str, Any]]) -> int | None:
  for change in changes:
    if change.get("field") == "hp" and change.get("delta") is not None:
      return int(change["delta"])
  return None


def _flatten_floor_span(content: str, *, experiment_id: int) -> dict[str, Any] | None:
  payload = json.loads(content)
  name = payload.get("name") or ""
  if not name.startswith("floor_"):
    return None
  attrs = payload.get("attributes") or {}
  deck_multiset = _parse_json_field(attrs.get("deck_multiset"), {})
  if isinstance(deck_multiset, dict):
    deck_multiset = {str(k): int(v) for k, v in deck_multiset.items()}
  else:
    deck_multiset = {}
  changes = _parse_json_field(attrs.get("character_changes"), [])
  hp_before = attrs.get("hp_before")
  hp_after = attrs.get("hp_after")
  net_hp_delta = _hp_delta_from_changes(changes)
  if net_hp_delta is None and hp_before is not None and hp_after is not None:
    net_hp_delta = int(hp_after) - int(hp_before)
  return {
      "experiment_id": experiment_id,
      "span_name": name,
      "mlflow_trace_id": _strip_quotes(attrs.get("mlflow.traceRequestId")),
      "floor": int(attrs.get("floor") or 0),
      "room_type": _strip_quotes(attrs.get("room_type")),
      "hp_before": hp_before,
      "hp_after": hp_after,
      "max_hp_before": attrs.get("max_hp_before"),
      "max_hp_after": attrs.get("max_hp_after"),
      "gold_before": attrs.get("gold_before"),
      "gold_after": attrs.get("gold_after"),
      "deck_size_before": attrs.get("deck_size_before"),
      "deck_size_after": attrs.get("deck_size_after"),
      "deck_multiset": deck_multiset,
      "relics": _comma_list(attrs.get("relics")),
      "potions": _comma_list(attrs.get("potions")),
      "encounter_id": _strip_quotes(attrs.get("encounter_id")),
      "enemies": attrs.get("enemies"),
      "damage_taken": attrs.get("damage_taken"),
      "survived": _parse_bool(attrs.get("survived")),
      "turns": attrs.get("turns"),
      "character_changes": changes,
      "net_hp_delta": net_hp_delta,
  }


def load_floor_spans(
    db_path: Path | str,
    *,
    experiment_id: int | None = 11,
    chunk_size: int = 2000,
    max_rowid: int | None = None,
) -> pd.DataFrame:
  """Scan spans table error-tolerantly and return floor span rows."""
  path = Path(db_path)
  con = sqlite3.connect(path)
  cur = con.cursor()
  rows: list[dict[str, Any]] = []
  rid = 0
  limit = max_rowid
  if limit is None:
    try:
      limit = int(cur.execute("SELECT MAX(rowid) FROM spans").fetchone()[0] or 0)
    except sqlite3.DatabaseError:
      limit = 10_000_000

  while rid <= limit:
    try:
      batch = cur.execute(
          "SELECT rowid, experiment_id, name, content "
          "FROM spans WHERE rowid >= ? AND rowid < ?",
          (rid, rid + chunk_size),
      ).fetchall()
    except sqlite3.DatabaseError:
      rid += chunk_size
      continue
    if not batch:
      break
    for _, exp_id, name, content in batch:
      if not name or not str(name).startswith("floor_"):
        continue
      if experiment_id is not None and exp_id != experiment_id:
        continue
      try:
        flat = _flatten_floor_span(content, experiment_id=int(exp_id))
      except (json.JSONDecodeError, TypeError, ValueError):
        continue
      if flat is not None:
        rows.append(flat)
    rid += chunk_size
  con.close()
  return pd.DataFrame(rows)


def load_combat_matchup_rows(
    db_path: Path | str,
    *,
    experiment_id: int | None = 11,
) -> pd.DataFrame:
  """Pre-combat state + realized damage/death for monster/elite/boss fights."""
  floors = load_floor_spans(db_path, experiment_id=experiment_id)
  if floors.empty:
    return pd.DataFrame()
  combat = floors[floors["room_type"].isin(_COMBAT_ROOMS)].copy()
  rows: list[dict[str, Any]] = []
  for _, span in combat.iterrows():
    trace_id = span.get("mlflow_trace_id")
    encounter_id = span.get("encounter_id")
    if not trace_id or not encounter_id:
      continue
    survived = span.get("survived")
    damage = span.get("damage_taken")
    rows.append(
        {
            "run_seed": str(trace_id),
            "floor": int(span["floor"]),
            "deck_multiset": span.get("deck_multiset") or {},
            "relics": span.get("relics") or [],
            "potions": span.get("potions") or [],
            "player_hp": span.get("hp_before"),
            "player_max_hp": span.get("max_hp_before"),
            "gold": span.get("gold_before"),
            "encounter_id": str(encounter_id),
            "room_type": span.get("room_type"),
            "damage_taken": float(damage) if damage is not None else None,
            "died": 0.0 if survived else 1.0,
            "source": "mlflow_db",
        }
    )
  return pd.DataFrame(rows)


def terminal_outcome_by_trace(floor_spans: pd.DataFrame) -> dict[str, int]:
  """Map trace_id -> 1 if boss survived, else 0."""
  labels: dict[str, int] = {}
  if floor_spans.empty or "mlflow_trace_id" not in floor_spans.columns:
    return labels
  for trace_id, group in floor_spans.groupby("mlflow_trace_id"):
    if not trace_id:
      continue
    boss = group[group["room_type"] == "boss"]
    if not boss.empty:
      survived = bool(boss.iloc[-1].get("survived"))
      labels[str(trace_id)] = 1 if survived else 0
    else:
      labels[str(trace_id)] = 0
  return labels
