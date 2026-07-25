"""Load ProbeCollector JSONL traces into tabular form."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
  """Load one JSONL file."""
  records: list[dict[str, Any]] = []
  with Path(path).open(encoding="utf-8") as fh:
    for line in fh:
      line = line.strip()
      if not line:
        continue
      records.append(json.loads(line))
  return records


def load_probe_dir(path: Path | str) -> dict[str, list[dict[str, Any]]]:
  """Load all ``*.jsonl`` files in a directory, grouped by ``record_type``."""
  grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
  root = Path(path)
  files = sorted(root.glob("*.jsonl"))
  if not files and root.suffix == ".jsonl":
    files = [root]
  for file_path in files:
    for record in load_jsonl(file_path):
      record_type = record.get("record_type", "unknown")
      grouped[record_type].append(record)
  return dict(grouped)


def _normalize_deck_multiset(value: Any) -> dict[str, int]:
  if isinstance(value, dict):
    return {str(k): int(v) for k, v in value.items()}
  if isinstance(value, str):
    parsed = json.loads(value)
    return {str(k): int(v) for k, v in parsed.items()}
  return {}


def _flatten_probe(record: dict[str, Any]) -> dict[str, Any]:
  state = record.get("character_state") or {}
  dist = record.get("distribution") or {}
  row = {
      "record_type": record.get("record_type"),
      "run_seed": record.get("run_seed", record.get("seed")),
      "floor": record.get("floor", state.get("floor")),
      "decision_type": record.get("decision_type"),
      "encounter_type": record.get("encounter_type"),
      "encounter_id": record.get("encounter_id"),
      "enc_seed": record.get("enc_seed"),
      "mlflow_run_id": record.get("mlflow_run_id"),
      "mlflow_trace_id": record.get("mlflow_trace_id"),
      "deck_multiset": _normalize_deck_multiset(state.get("deck_multiset", {})),
      "relics": list(state.get("relics") or []),
      "potions": list(state.get("potions") or []),
      "player_hp": state.get("player_hp"),
      "player_max_hp": state.get("player_max_hp"),
      "gold": state.get("gold"),
      "pred_expected_damage": dist.get("expected_damage"),
      "pred_mean_score": dist.get("mean_score"),
      "pred_death_rate": dist.get("death_rate"),
      "pred_survival_rate": dist.get("survival_rate"),
      "pred_n": dist.get("n"),
      "pred_std_score": dist.get("std_score"),
  }
  for key in (
      "probe_nodes",
      "probe_sims",
      "combat_nodes",
      "combat_sims",
      "rollout_mode",
  ):
    if key in record:
      row[f"pilot_{key}"] = record[key]
  return row


def _flatten_outcome(record: dict[str, Any]) -> dict[str, Any]:
  return {
      "record_type": record.get("record_type"),
      "run_seed": record.get("run_seed", record.get("seed")),
      "floor": record.get("floor"),
      "room_type": record.get("room_type"),
      "encounter_id": record.get("encounter_id"),
      "damage_taken": record.get("damage_taken"),
      "max_hp_gained": record.get("max_hp_gained"),
      "survived": record.get("survived"),
      "turns": record.get("turns"),
      "mlflow_run_id": record.get("mlflow_run_id"),
      "mlflow_trace_id": record.get("mlflow_trace_id"),
  }


_FLATTENERS = {
    "probe": _flatten_probe,
    "outcome": _flatten_outcome,
}


def records_to_dataframe(
    records: list[dict[str, Any]],
    record_type: str,
) -> pd.DataFrame:
  """Flatten probe/outcome records into a DataFrame."""
  flattener = _FLATTENERS.get(record_type)
  if flattener is None:
    return pd.DataFrame(records)
  rows = [flattener(r) for r in records]
  return pd.DataFrame(rows)
