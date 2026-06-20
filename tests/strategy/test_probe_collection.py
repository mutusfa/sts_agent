"""Tests for full-run probe / outcome data collection."""

from __future__ import annotations

import json
from collections import Counter
from unittest.mock import MagicMock, patch

import mlflow
import pytest

from sts_agent.run import run_act1
from sts_agent.tracing import setup_tracing
from sts_agent.strategy import SimStrategyAgent
from sts_agent.strategy.probe_data import (
    ProbeCollector,
    ProbeContext,
    probe_context,
)
from sts_agent.strategy.simulate import SimDistribution, probe_encounter
from sts_env.run.character import Character
from sts_env.run.changelog import CharacterChange, RoomRecord, finish_room, snapshot_from_character
from sts_env.run.orchestrator import PotionRecord


@pytest.fixture
def ironclad() -> Character:
    return Character.ironclad()


def _mock_dist(**kwargs) -> SimDistribution:
    defaults = dict(
        mean_score=10.0,
        std_score=2.0,
        max_score=20.0,
        n=50,
        deaths=0,
        start_hp=80,
        max_hp=80,
    )
    defaults.update(kwargs)
    return SimDistribution(**defaults)


class TestProbeHook:
    def test_probe_encounter_logs_when_context_set(self, ironclad):
        collector = ProbeCollector()
        ctx = ProbeContext(
            collector=collector,
            decision_type="pick_card",
            floor=1,
            run_seed=42,
            option="Anger",
        )
        fake_dist = _mock_dist()

        with probe_context(ctx):
            with patch(
                "sts_agent.strategy.simulate.MCTSPlanner",
            ) as mock_planner_cls:
                mock_planner = MagicMock()
                mock_planner.last_stats = {
                    "mean": 10.0,
                    "std": 2.0,
                    "max": 20.0,
                    "n": 50,
                    "deaths": 0,
                }
                mock_planner_cls.return_value = mock_planner
                mock_combat = MagicMock()
                mock_obs = MagicMock()
                mock_obs.player_hp = 80
                mock_obs.player_max_hp = 80
                mock_combat.observe.return_value = mock_obs
                with patch(
                    "sts_agent.strategy.simulate.build_combat",
                    return_value=mock_combat,
                ):
                    probe_encounter(ironclad, "easy", "jaw_worm", 99)

        probes = [r for r in collector.raw_records if r["record_type"] == "probe"]
        assert len(probes) == 1
        assert probes[0]["decision_type"] == "pick_card"
        assert probes[0]["option"] == "Anger"


class TestMlflowLinkage:
    def test_log_raw_includes_run_and_trace_ids(self, tmp_path):
        setup_tracing(experiment_name="probe-linkage-test")
        jsonl = tmp_path / "linked.jsonl"
        collector = ProbeCollector(jsonl, run_seed=42)

        @mlflow.trace(name="pick_card")
        def logged_decision() -> None:
            collector.log_raw({"record_type": "decision", "decision_type": "pick_card"})

        with mlflow.start_run(run_name="seed=42"):
            run_id = mlflow.active_run().info.run_id
            collector.mlflow_run_id = run_id
            logged_decision()

        row = json.loads(jsonl.read_text().strip())
        assert row["run_seed"] == 42
        assert row["mlflow_run_id"] == run_id
        assert row["mlflow_trace_id"].startswith("tr-")
        assert row["mlflow_span_id"]
        assert row["mlflow_span_name"] == "pick_card"

    def test_run_act1_jsonl_has_mlflow_run_id(self, tmp_path):
        setup_tracing(experiment_name="probe-linkage-run-act1")
        jsonl = tmp_path / "run.jsonl"
        agent = SimStrategyAgent(
            max_encounters_to_sim=1,
            sim_nodes=50,
            sim_sims=50,
            seed=42,
            probe_jsonl=jsonl,
        )
        mock_planner = MagicMock()
        mock_planner.act.return_value = MagicMock()
        mock_planner.potion_costs = {}

        mock_obs = MagicMock()
        mock_obs.player_dead = False
        mock_obs.player_hp = 70
        mock_obs.player_max_hp = 80
        mock_obs.turn = 2
        mock_obs.done = True

        mock_combat = MagicMock()
        mock_combat.observe.return_value = mock_obs
        mock_combat.damage_taken = 5
        mock_combat.max_hp_gained = 0
        mock_combat._state.potions = []
        mock_combat._state.player_hp = 70
        mock_combat._state.player_max_hp = 80
        enemy = MagicMock()
        enemy.name = "Jaw Worm"
        mock_combat._state.enemies = [enemy]

        with mlflow.start_run(run_name="seed=42"):
            run_id = mlflow.active_run().info.run_id
            with (
                patch("sts_env.run.builder.build_combat", return_value=mock_combat),
                patch("sts_agent.run._run_battle", return_value=5),
            ):
                run_act1(mock_planner, seed=42, strategy_agent=agent, use_map=True)

        lines = [json.loads(line) for line in jsonl.read_text().splitlines()]
        assert lines
        assert all(row.get("mlflow_run_id") == run_id for row in lines)


class TestProbeCollectorSerialization:
    def test_room_and_potion_flush(self, tmp_path, ironclad):
        jsonl = tmp_path / "run.jsonl"
        collector = ProbeCollector(jsonl, run_seed=7)
        before = snapshot_from_character(ironclad)
        ironclad.add_card("Anger")
        room = finish_room(before, ironclad, floor=2, room_type="monster")
        collector.flush_room_log([room])
        collector.flush_potion_log(
            [PotionRecord("BloodPotion", gained_floor=2, spent_floor=3)]
        )

        lines = [json.loads(line) for line in jsonl.read_text().splitlines()]
        types = Counter(row["record_type"] for row in lines)
        assert types["room_delta"] == 1
        assert types["potion_lifecycle"] == 1
        assert lines[0]["changes"][0]["field"] == "card_added"

    def test_mixed_record_types_parse(self, tmp_path):
        collector = ProbeCollector(tmp_path / "mixed.jsonl", run_seed=1)
        collector.log_path_step(floor=1, coord=(0, 1), committed_path=[(0, 1)])
        collector.log_outcome(
            {"floor": 1, "room_type": "monster", "damage_taken": 5, "survived": True}
        )
        collector.log_potion_spend(
            {
                "floor": 1,
                "spent_potion_ids": ["BlockPotion"],
                "damage_taken": 0,
                "survived": True,
            }
        )
        lines = [json.loads(line) for line in (tmp_path / "mixed.jsonl").read_text().splitlines()]
        assert {row["record_type"] for row in lines} == {
            "path_step",
            "outcome",
            "potion_spend",
        }


class TestRunAct1Collection:
    def test_map_run_emits_multiple_record_types(self, tmp_path):
        agent = SimStrategyAgent(
            max_encounters_to_sim=1,
            sim_nodes=50,
            sim_sims=50,
            seed=42,
            probe_jsonl=tmp_path / "run.jsonl",
        )
        mock_planner = MagicMock()
        mock_planner.act.return_value = MagicMock()
        mock_planner.potion_costs = {}

        mock_obs = MagicMock()
        mock_obs.player_dead = False
        mock_obs.player_hp = 70
        mock_obs.player_max_hp = 80
        mock_obs.turn = 2
        mock_obs.done = True

        mock_combat = MagicMock()
        mock_combat.observe.return_value = mock_obs
        mock_combat.damage_taken = 5
        mock_combat.max_hp_gained = 0
        mock_combat._state.potions = []
        mock_combat._state.player_hp = 70
        mock_combat._state.player_max_hp = 80
        mock_combat._state.enemies = []
        enemy = MagicMock()
        enemy.name = "Jaw Worm"
        mock_combat._state.enemies = [enemy]

        with (
            patch("sts_env.run.builder.build_combat", return_value=mock_combat),
            patch("sts_agent.run._run_battle", return_value=5),
        ):
            run_act1(mock_planner, seed=42, strategy_agent=agent, use_map=True)

        lines = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text().splitlines()]
        types = Counter(row.get("record_type") for row in lines)
        assert types["decision"] >= 1
        assert "room_delta" in types or types.get("outcome", 0) >= 1

    def test_potion_eval_decision_when_potions_held(self, tmp_path):
        agent = SimStrategyAgent(
            max_encounters_to_sim=1,
            sim_nodes=50,
            sim_sims=50,
            seed=99,
            probe_jsonl=tmp_path / "potion.jsonl",
        )
        mock_planner = MagicMock()
        mock_planner.potion_costs = {}
        mock_planner.static_potion_costs = None

        mock_obs = MagicMock()
        mock_obs.player_dead = False
        mock_obs.player_hp = 70
        mock_obs.player_max_hp = 80
        mock_obs.turn = 2

        mock_combat = MagicMock()
        mock_combat.observe.return_value = mock_obs
        mock_combat._state.potions = ["BlockPotion"]
        mock_combat._state.player_hp = 70
        mock_combat._state.player_max_hp = 80
        mock_combat._state.enemies = []
        enemy = MagicMock()
        enemy.name = "Cultist"
        mock_combat._state.enemies = [enemy]

        fake_dist = _mock_dist()

        with (
            patch("sts_env.run.builder.build_combat", return_value=mock_combat),
            patch("sts_agent.run._run_battle", return_value=3),
            patch(
                "sts_agent.strategy.evaluate_potions.probe_encounter",
                return_value=fake_dist,
            ),
        ):
            run_act1(mock_planner, seed=99, strategy_agent=agent, use_map=False)

        lines = [json.loads(line) for line in (tmp_path / "potion.jsonl").read_text().splitlines()]
        potion_decisions = [
            row
            for row in lines
            if row.get("record_type") == "decision"
            and row.get("decision_type") == "potion_eval"
        ]
        assert len(potion_decisions) >= 1
        assert "assigned_costs" in potion_decisions[0].get("extra", {})
