"""Join probe predictions to realized combat outcomes."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def _deck_key(multiset: Any) -> str:
  if isinstance(multiset, str):
    multiset = json.loads(multiset)
  if not isinstance(multiset, dict):
    return "{}"
  normalized = {str(k): int(v) for k, v in multiset.items()}
  return json.dumps(normalized, sort_keys=True)


def _join_keys(row: pd.Series, *, use_trace: bool) -> tuple[Any, ...]:
  if use_trace and pd.notna(row.get("mlflow_trace_id")):
    return (
        row.get("mlflow_trace_id"),
        int(row.get("floor") or 0),
        str(row.get("encounter_id") or ""),
        _deck_key(row.get("deck_multiset")),
    )
  return (
      row.get("run_seed"),
      int(row.get("floor") or 0),
      str(row.get("encounter_id") or ""),
      _deck_key(row.get("deck_multiset")),
  )


def join_probes_to_outcomes(
    probes: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
  """Align probe rows to realized fight outcomes.

  Match on ``mlflow_trace_id`` when both sides have it; otherwise
  ``run_seed`` + floor + encounter_id + deck multiset.
  """
  if probes.empty or outcomes.empty:
    return pd.DataFrame()

  use_trace = (
      "mlflow_trace_id" in probes.columns
      and "mlflow_trace_id" in outcomes.columns
      and probes["mlflow_trace_id"].notna().any()
      and outcomes["mlflow_trace_id"].notna().any()
  )

  probe_rows = probes.copy()
  outcome_rows = outcomes.copy()
  probe_rows["_join_key"] = probe_rows.apply(
      lambda r: _join_keys(r, use_trace=use_trace), axis=1
  )
  outcome_rows["_join_key"] = outcome_rows.apply(
      lambda r: _join_keys(r, use_trace=use_trace), axis=1
  )

  # Outcomes may lack deck_multiset (JSONL); allow join without deck key.
  outcome_cols = [
      "floor",
      "encounter_id",
      "damage_taken",
      "survived",
      "room_type",
      "mlflow_trace_id",
      "run_seed",
  ]
  outcome_subset = outcome_rows[
      [c for c in outcome_cols if c in outcome_rows.columns] + ["_join_key"]
  ].rename(
      columns={
          "damage_taken": "actual_damage_taken",
          "survived": "actual_survived",
      }
  )

  if "deck_multiset" not in outcome_rows.columns:
    # Relax join: run_seed/trace + floor + encounter only
    def relaxed_key(row: pd.Series) -> tuple[Any, ...]:
      if use_trace and pd.notna(row.get("mlflow_trace_id")):
        return (
            row.get("mlflow_trace_id"),
            int(row.get("floor") or 0),
            str(row.get("encounter_id") or ""),
        )
      return (
          row.get("run_seed"),
          int(row.get("floor") or 0),
          str(row.get("encounter_id") or ""),
      )

    probe_rows["_join_key"] = probe_rows.apply(relaxed_key, axis=1)
    outcome_subset["_join_key"] = outcome_rows.apply(relaxed_key, axis=1)

  merged = probe_rows.merge(outcome_subset, on="_join_key", how="inner", suffixes=("", "_out"))
  if merged.empty:
    return merged

  merged = merged.drop(columns=["_join_key"], errors="ignore")
  if "actual_survived" in merged.columns:
    merged["actual_survived"] = merged["actual_survived"].map(bool)
  # Deduplicate: keep closest HP match when multiple probes per fight
  if "player_hp" in merged.columns:
    merged = merged.sort_values("player_hp").drop_duplicates(
        subset=[
            c
            for c in (
                "run_seed",
                "mlflow_trace_id",
                "floor",
                "encounter_id",
            )
            if c in merged.columns
        ],
        keep="first",
    )
  return merged.reset_index(drop=True)
