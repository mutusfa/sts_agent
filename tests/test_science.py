"""Tests for counterfactual science runs."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import mlflow
import pytest

from sts_agent.science import DecisionOverride, _OverrideStrategyAgent, run_for_science
from sts_agent.strategy.base import BaseStrategyAgent


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path):
    db_uri = f"sqlite:///{tmp_path / 'science.db'}"
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment("test-science")
    yield


class TestOverrideStrategyAgent:
    def test_overrides_pick_card_at_target_floor(self):
        inner = BaseStrategyAgent(seed=0)
        override = DecisionOverride(
            floor=5,
            decision_type="pick_card",
            counterfactual="Inflame",
            baseline="Anger",
        )
        agent = _OverrideStrategyAgent(inner, override)

        char = MagicMock()
        char.floor = 5

        pick = agent.pick_card(char, ["Anger", "Inflame"], [], seed=1)
        assert pick == "Inflame"

    def test_delegates_other_floors(self):
        inner = BaseStrategyAgent(seed=0)
        override = DecisionOverride(
            floor=5,
            decision_type="pick_card",
            counterfactual="Inflame",
        )
        agent = _OverrideStrategyAgent(inner, override)

        char = MagicMock()
        char.floor = 4

        with patch.object(inner, "pick_card", return_value="Anger") as mock_pick:
            pick = agent.pick_card(char, ["Anger", "Inflame"], [], seed=1)
        assert pick == "Anger"
        mock_pick.assert_called_once()


class TestRunForScience:
    def test_sets_mlflow_tags(self):
        fake_result = MagicMock()
        fake_result.victory = True
        fake_result.floors_cleared = 10
        fake_result.damage_taken_total = 12

        override = DecisionOverride(
            floor=3,
            decision_type="pick_card",
            counterfactual="Feed",
            baseline="Anger",
        )

        with patch("sts_agent.science.run_act1", return_value=fake_result):
            run_for_science(
                MagicMock(),
                seed=42,
                override=override,
                parent_run_id="parent-abc",
            )

        client = mlflow.MlflowClient()
        exp = mlflow.get_experiment_by_name("test-science")
        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        assert len(runs) == 1
        tags = runs[0].data.tags
        assert tags.get("for_science") == "true"
        assert tags.get("parent_run_id") == "parent-abc"
        assert tags.get("fork_floor") == "3"
        assert tags.get("decision_type") == "pick_card"
        assert tags.get("baseline_choice") == "Anger"
        assert tags.get("counterfactual_choice") == "Feed"
