"""Tests for run_data_collection_batch budget resolution."""

from run_data_collection_batch import resolve_sim_budgets


def test_resolve_sim_budgets_defaults():
    b = resolve_sim_budgets(
        sim_nodes=None,
        sim_sims=None,
        probe_nodes=None,
        probe_sims=None,
        combat_nodes=None,
        combat_sims=None,
    )
    assert b.probe_sims == b.combat_sims == 1000
    assert b.probe_nodes == b.combat_nodes == 1000


def test_resolve_sim_budgets_shared_override():
    b = resolve_sim_budgets(
        sim_nodes=500,
        sim_sims=200,
        probe_nodes=None,
        probe_sims=None,
        combat_nodes=None,
        combat_sims=None,
    )
    assert b.probe_sims == b.combat_sims == 200
    assert b.probe_nodes == b.combat_nodes == 500


def test_resolve_sim_budgets_split_probe_and_combat():
    b = resolve_sim_budgets(
        sim_nodes=1000,
        sim_sims=1000,
        probe_nodes=300,
        probe_sims=100,
        combat_nodes=2000,
        combat_sims=500,
    )
    assert b.probe_sims == 100
    assert b.probe_nodes == 300
    assert b.combat_sims == 500
    assert b.combat_nodes == 2000
