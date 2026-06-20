"""Tests for MLflow tracing instrumentation.

Covers:
- setup_tracing() enables dspy autolog
- StrategyAgent.pick_card creates traces with game context attributes
- run_act1 creates a top-level trace when mlflow run is active
- Per-floor spans capture room type, state on entry/exit, and combat stats
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import mlflow
import pytest

from sts_agent.run import RunResult
from sts_env.run.character import Character
from tests.map_helpers import begin_linear_map, ironclad_on_linear_map


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path):
    """Point MLflow at a temporary SQLite DB for test isolation."""
    db_uri = f"sqlite:///{tmp_path / 'test.db'}"
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment("test-tracing")
    yield
    try:
        mlflow.dspy.autolog(disable=True)
    except Exception:
        pass


@pytest.fixture
def mock_ensure_lm():
    """Patch ensure_lm so no real API calls happen."""
    with patch("sts_agent.strategy.llm_agent.ensure_lm"):
        yield


def _ironclad() -> Character:
    return Character.ironclad()


def _upcoming() -> list[tuple[str, str]]:
    return [
        ("easy", "jaw_worm"),
        ("hard", "byrds"),
        ("elite", "Gremlin Nob"),
    ]


def _get_traces():
    """Helper: retrieve all traces from the test experiment."""
    exp = mlflow.get_experiment_by_name("test-tracing")
    client = mlflow.MlflowClient()
    return client.search_traces(locations=[exp.experiment_id], max_results=100)


# ---------------------------------------------------------------------------
# setup_tracing tests
# ---------------------------------------------------------------------------


class TestSetupTracing:
    def test_enables_dspy_autolog(self):
        from sts_agent.tracing import setup_tracing

        with patch("mlflow.dspy.autolog") as mock_autolog:
            setup_tracing()
            mock_autolog.assert_called_once()

    def test_sets_experiment_name(self):
        from sts_agent.tracing import setup_tracing

        with patch("mlflow.dspy.autolog"):
            setup_tracing(experiment_name="custom-experiment")

        exp = mlflow.get_experiment_by_name("custom-experiment")
        assert exp is not None

    def test_uses_custom_tracking_uri(self, tmp_path):
        from sts_agent.tracing import setup_tracing

        uri = f"sqlite:///{tmp_path / 'custom.db'}"
        with patch("mlflow.dspy.autolog"):
            setup_tracing(tracking_uri=uri)

        assert mlflow.get_tracking_uri() == uri


# ---------------------------------------------------------------------------
# pick_card tracing tests
# ---------------------------------------------------------------------------


class TestPickCardTracing:
    """pick_card should create an MLflow trace with game context attributes."""

    def test_creates_trace_with_pick_result(self, mock_ensure_lm):
        from sts_agent.strategy.llm_agent import StrategyAgent

        agent = StrategyAgent()
        begin_linear_map(agent)
        mock_result = MagicMock()
        mock_result.pick = "Anger"

        with (
            mlflow.start_run(run_name="test-pick"),
            patch("sts_agent.strategy.llm_agent.dspy.ReActV2", return_value=MagicMock(return_value=mock_result)),
        ):
            pick = agent.pick_card(
                ironclad_on_linear_map(), ["Anger", "Inflame", "Feed"], _upcoming(), seed=42,
            )

        assert pick == "Anger"
        traces = _get_traces()
        assert len(traces) >= 1

        pick_trace = None
        for t in traces:
            for span in t.data.spans:
                if "pick_card" in span.name:
                    pick_trace = t
                    break
        assert pick_trace is not None, "No pick_card trace found"

    def test_trace_captures_card_choices_attribute(self, mock_ensure_lm):
        from sts_agent.strategy.llm_agent import StrategyAgent

        agent = StrategyAgent()
        begin_linear_map(agent)
        mock_result = MagicMock()
        mock_result.pick = "Feed"

        with (
            mlflow.start_run(run_name="test-attrs"),
            patch("sts_agent.strategy.llm_agent.dspy.ReActV2", return_value=MagicMock(return_value=mock_result)),
        ):
            agent.pick_card(
                ironclad_on_linear_map(), ["Anger", "Inflame", "Feed"], _upcoming(), seed=42,
            )

        traces = _get_traces()
        pick_span = None
        for t in traces:
            for span in t.data.spans:
                if "pick_card" in span.name:
                    pick_span = span
                    break
        assert pick_span is not None

        attrs = pick_span.attributes
        assert attrs.get("card_choices") == "Anger, Inflame, Feed"
        assert attrs.get("pick") == "Feed"
        assert attrs.get("fallback") is False

    def test_trace_marks_forced_pick_as_fallback(self, mock_ensure_lm):
        from sts_agent.strategy.llm_agent import StrategyAgent

        agent = StrategyAgent(timeout_seconds=0)
        begin_linear_map(agent)

        with mlflow.start_run(run_name="test-fallback"):
            pick = agent.pick_card(
                ironclad_on_linear_map(), ["Anger", "Inflame", "Feed"], _upcoming(), seed=42,
            )

        assert pick == "Feed"
        traces = _get_traces()

        pick_span = None
        for t in traces:
            for span in t.data.spans:
                if "pick_card" in span.name:
                    pick_span = span
                    break
        assert pick_span is not None
        assert pick_span.attributes.get("fallback") is True


# ---------------------------------------------------------------------------
# run_act1 tracing tests
# ---------------------------------------------------------------------------


class TestRunAct1Tracing:
    def test_creates_top_level_trace(self):
        from sts_agent.run import run_act1
        from sts_env.combat.state import Action

        # Use a mock planner that ends turns to keep tests fast
        mock_planner = MagicMock()
        mock_planner.act.return_value = Action.end_turn()

        with mlflow.start_run(run_name="test-run"):
            result = run_act1(mock_planner, seed=42, use_map=False)

        assert isinstance(result.victory, bool)
        traces = _get_traces()

        run_trace_names = [s.name for t in traces for s in t.data.spans]
        assert any("run_act1" in name for name in run_trace_names), (
            f"No run_act1 trace found. Got spans: {run_trace_names}"
        )


# ---------------------------------------------------------------------------
# run_hermes tracing tests
# ---------------------------------------------------------------------------


class TestHermesCliTracing:
    def test_creates_mlflow_run_with_params(self):
        from run_hermes import run

        fake_result = RunResult(
            victory=True,
            floors_cleared=8,
            total_floors=8,
            final_hp=50,
            max_hp=80,
            damage_taken_total=30,
            max_hp_gained_total=0,
        )

        with (
            patch("run_hermes._setup_logging"),
            patch("run_hermes.setup_tracing"),
            patch("run_hermes.run_act1", return_value=fake_result),
        ):
            run(["--agent", "none", "--seed", "42"])

        # The run was created under the fixture's tracking URI + experiment
        client = mlflow.MlflowClient()
        exp = mlflow.get_experiment_by_name("test-tracing")
        if exp is None:
            # setup_tracing was patched so experiment may differ;
            # search all experiments
            all_exps = client.search_experiments()
            runs = []
            for e in all_exps:
                runs.extend(client.search_runs(experiment_ids=[e.experiment_id]))
        else:
            runs = client.search_runs(experiment_ids=[exp.experiment_id])

        hermes_runs = [
            r
            for r in runs
            if r.data.params.get("agent") == "none"
            and r.data.params.get("seed") == "42"
        ]
        assert len(hermes_runs) >= 1, "No MLflow run created by hermes CLI"

        run_data = hermes_runs[0].data
        assert run_data.params.get("agent") == "none"
        assert run_data.params.get("seed") == "42"


# ---------------------------------------------------------------------------
# Per-floor span tracing tests
# ---------------------------------------------------------------------------


def _get_spans_by_prefix(traces, prefix: str):
    """Return all spans whose name starts with prefix, across all traces."""
    return [
        span
        for t in traces
        for span in t.data.spans
        if span.name.startswith(prefix)
    ]


def _mock_combat_ctx(damage: int = 0):
    """Return a context manager that patches build_combat + _run_battle for fast tests.

    The mock combat always reports the player survived with the given damage taken.
    """
    mock_obs = MagicMock()
    mock_obs.player_dead = False
    mock_obs.player_hp = 80
    mock_obs.player_max_hp = 80
    mock_obs.turn = 3
    mock_obs.done = True

    mock_combat = MagicMock()
    mock_combat.observe.return_value = mock_obs
    mock_combat.damage_taken = damage
    mock_combat.max_hp_gained = 0
    mock_combat._state.potions = []

    from unittest.mock import patch as _patch
    from contextlib import ExitStack
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        with ExitStack() as stack:
            stack.enter_context(_patch("sts_env.run.builder.build_combat", return_value=mock_combat))
            stack.enter_context(_patch("sts_agent.run._run_battle", return_value=damage))
            yield mock_combat

    return _ctx()


class TestFloorTracing:
    """Per-floor spans should capture room type and state on entry/exit."""

    def test_creates_floor_spans_for_linear_run(self):
        from sts_agent.run import run_act1

        with (
            mlflow.start_run(run_name="floor-spans-test"),
            _mock_combat_ctx(damage=0),
        ):
            result = run_act1(MagicMock(), seed=42, use_map=False)

        traces = _get_traces()
        floor_spans = _get_spans_by_prefix(traces, "floor_")

        assert len(floor_spans) > 0, "No floor_* spans found"
        assert len(floor_spans) == result.total_floors, (
            f"Expected {result.total_floors} floor spans, got {len(floor_spans)}"
        )

        # Every span should have room_type, hp_before, hp_after
        for span in floor_spans:
            attrs = span.attributes
            assert "room_type" in attrs, f"Span {span.name} missing room_type"
            assert "hp_before" in attrs, f"Span {span.name} missing hp_before"
            assert "hp_after" in attrs, f"Span {span.name} missing hp_after"

    def test_combat_floor_records_damage_and_survival(self):
        from sts_agent.run import run_act1

        with (
            mlflow.start_run(run_name="combat-span-test"),
            _mock_combat_ctx(damage=15),
        ):
            run_act1(MagicMock(), seed=42, use_map=False)

        traces = _get_traces()
        floor_spans = _get_spans_by_prefix(traces, "floor_")

        # All floors in linear mode are combat floors
        combat_spans = [
            s for s in floor_spans
            if s.attributes.get("room_type") in ("easy", "hard", "elite", "boss", "monster")
        ]
        assert len(combat_spans) > 0, "No combat floor spans found"

        for span in combat_spans:
            attrs = span.attributes
            assert "damage_taken" in attrs, f"Combat span {span.name} missing damage_taken"
            assert "survived" in attrs, f"Combat span {span.name} missing survived"
            assert "encounter_id" in attrs, f"Combat span {span.name} missing encounter_id"


# ---------------------------------------------------------------------------
# SimStrategyAgent tracing tests
# ---------------------------------------------------------------------------


def _mock_sim_distribution(**overrides) -> "SimDistribution":
    from sts_agent.strategy.simulate import SimDistribution

    defaults = dict(
        mean_score=10.0,
        std_score=5.0,
        max_score=20.0,
        n=100,
        deaths=5,
        start_hp=80,
        max_hp=80,
    )
    defaults.update(overrides)
    return SimDistribution(**defaults)


class TestSimStrategyAgentTracing:
    """SimStrategyAgent pick_card should create MLflow traces with probe data."""

    def test_creates_pick_card_trace_with_evaluations(self, tmp_path):
        from sts_agent.strategy.sim_agent import SimStrategyAgent

        agent = SimStrategyAgent(
            max_encounters_to_sim=2,
            probe_jsonl=tmp_path / "probes.jsonl",
        )
        begin_linear_map(agent)

        dist = _mock_sim_distribution()

        with (
            mlflow.start_run(run_name="sim-pick-test"),
            patch("sts_agent.strategy.sim_agent.probe_encounter", return_value=dist),
            patch("sts_agent.strategy.sim_agent.probe_with_card", return_value=dist),
        ):
            pick = agent.pick_card(
                ironclad_on_linear_map(),
                ["Anger", "Inflame"],
                _upcoming(),
                seed=42,
                sts_map=agent._sts_map,
                current_position=(2, 0),
            )

        assert pick is not None
        traces = _get_traces()
        pick_span = None
        for t in traces:
            for span in t.data.spans:
                if span.name == "pick_card":
                    pick_span = span
                    break
        assert pick_span is not None, "No pick_card trace found"

        attrs = pick_span.attributes
        assert attrs.get("card_choices") == "Anger, Inflame"
        assert attrs.get("pick") == pick
        assert int(attrs.get("evaluation_count", 0)) == 3  # skip + 2 cards

        assert len(agent.probe_collector.records) == 1
        record = agent.probe_collector.records[0]
        assert record.decision_type == "pick_card"
        assert len(record.evaluations) == 3
        assert all("per_encounter" in ev for ev in record.evaluations)

        jsonl_lines = (tmp_path / "probes.jsonl").read_text(encoding="utf-8").strip()
        assert jsonl_lines

    def test_probe_collector_dedupes_identical_context(self):
        from sts_agent.strategy.probe_data import ProbeCollector, ProbeDecisionRecord

        collector = ProbeCollector()
        record = ProbeDecisionRecord(
            decision_type="pick_card",
            floor=3,
            seed=1,
            character_state={"deck_multiset": {"Strike": 5}},
            card_choices=["Anger"],
            evaluations=[{"card_id": None}],
        )
        collector.record(record)
        collector.record(record)
        assert len(collector.records) == 1
