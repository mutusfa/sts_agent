"""Tests for run-level probe cache and SimStrategyAgent speed optimizations."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from sts_agent.strategy import SimStrategyAgent
from sts_agent.strategy.probe_data import (
    ProbeCache,
    character_probe_fingerprint,
    probe_cache_key,
)
from sts_agent.strategy.simulate import SimDistribution, probe_encounter
from sts_env.run.character import Character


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


class TestCharacterProbeFingerprint:
    def test_deck_multiset_distinguishes_cards(self, ironclad):
        fp1 = character_probe_fingerprint(ironclad)
        ironclad.add_card("Anger")
        fp2 = character_probe_fingerprint(ironclad)
        assert fp1 != fp2

    def test_upgrades_distinguish(self, ironclad):
        ironclad.deck[0] = "Strike+"
        fp_upgraded = character_probe_fingerprint(ironclad)
        ironclad.deck[0] = "Strike"
        fp_base = character_probe_fingerprint(ironclad)
        assert fp_upgraded != fp_base


class TestProbeCacheKey:
    def test_same_state_same_key(self, ironclad):
        k1 = probe_cache_key(
            ironclad, "easy", "jaw_worm", 99, max_nodes=100, simulations=100,
        )
        k2 = probe_cache_key(
            ironclad, "easy", "jaw_worm", 99, max_nodes=100, simulations=100,
        )
        assert k1 == k2

    def test_budget_part_of_key(self, ironclad):
        low = probe_cache_key(
            ironclad, "easy", "jaw_worm", 99, max_nodes=100, simulations=100,
        )
        high = probe_cache_key(
            ironclad, "easy", "jaw_worm", 99, max_nodes=5000, simulations=5000,
        )
        assert low != high

    def test_potion_costs_part_of_key(self, ironclad):
        no_cost = probe_cache_key(
            ironclad, "easy", "jaw_worm", 99, max_nodes=100, simulations=100,
        )
        with_cost = probe_cache_key(
            ironclad,
            "easy",
            "jaw_worm",
            99,
            max_nodes=100,
            simulations=100,
            potion_costs={"BlockPotion": 5.0},
        )
        assert no_cost != with_cost


class TestProbeCache:
    def test_identical_calls_hit_cache(self, ironclad):
        cache = ProbeCache()
        fake_dist = _mock_dist()

        with patch(
            "sts_agent.strategy.simulate._probe_encounter_uncached",
            return_value=fake_dist,
        ) as mock_probe:
            d1 = probe_encounter(
                ironclad, "easy", "jaw_worm", 99,
                max_nodes=100, simulations=100, probe_cache=cache,
            )
            d2 = probe_encounter(
                ironclad, "easy", "jaw_worm", 99,
                max_nodes=100, simulations=100, probe_cache=cache,
            )

        assert d1 is d2
        assert mock_probe.call_count == 1
        assert cache.stats.mcts_calls == 1
        assert cache.stats.cache_hits == 1

    def test_different_deck_misses_cache(self, ironclad):
        cache = ProbeCache()
        fake_dist = _mock_dist()

        with patch(
            "sts_agent.strategy.simulate._probe_encounter_uncached",
            return_value=fake_dist,
        ) as mock_probe:
            probe_encounter(
                ironclad, "easy", "jaw_worm", 99,
                max_nodes=100, simulations=100, probe_cache=cache,
            )
            ironclad.add_card("Anger")
            probe_encounter(
                ironclad, "easy", "jaw_worm", 99,
                max_nodes=100, simulations=100, probe_cache=cache,
            )

        assert mock_probe.call_count == 2

    def test_clear_resets_store(self, ironclad):
        cache = ProbeCache()
        fake_dist = _mock_dist()

        with patch(
            "sts_agent.strategy.simulate._probe_encounter_uncached",
            return_value=fake_dist,
        ) as mock_probe:
            probe_encounter(
                ironclad, "easy", "jaw_worm", 99,
                max_nodes=100, simulations=100, probe_cache=cache,
            )
            cache.clear()
            probe_encounter(
                ironclad, "easy", "jaw_worm", 99,
                max_nodes=100, simulations=100, probe_cache=cache,
            )

        assert mock_probe.call_count == 2


class TestSimStrategyAgentProbeCache:
    def test_agent_exposes_probe_cache_and_stats(self):
        agent = SimStrategyAgent(seed=0)
        assert isinstance(agent.probe_cache, ProbeCache)
        assert agent.probe_stats["mcts_calls"] == 0

    def test_begin_map_run_clears_cache(self):
        agent = SimStrategyAgent(seed=0)
        agent.probe_cache.stats.mcts_calls = 5
        agent.begin_map_run(None, seed=42)
        assert agent.probe_cache.stats.mcts_calls == 0


class TestShopBaselineDedup:
    def test_buy_potion_reuses_iteration_baseline(self, ironclad):
        from sts_agent.strategy.shop_eval import (
            ShopInventory,
            ShopScore,
            evaluate_shop_option,
        )

        inv = ShopInventory(
            cards=[],
            potions=[("FirePotion", 50)],
            relics=[None, None, None],
            remove_cost=75,
        )
        baseline = ShopScore(
            action="leave",
            total_expected_damage=50.0,
            total_survival_rate=0.9,
            worst_max_score=100.0,
        )

        with patch(
            "sts_agent.strategy.shop_eval.evaluate_shop_baseline",
        ) as mock_baseline:
            with patch(
                "sts_agent.strategy.shop_eval._eval_single",
                return_value=10.0,
            ):
                evaluate_shop_option(
                    "buy_potion:0",
                    ironclad,
                    inv,
                    [("elite", "")],
                    seed=1,
                    baseline=baseline,
                )

        mock_baseline.assert_not_called()


class TestShopRemoveCap:
    def test_unlimited_by_default(self, ironclad):
        from sts_agent.strategy.shop_eval import ShopInventory, list_shop_candidates

        ironclad.gold = 500
        for i in range(12):
            ironclad.add_card(f"Card{i}")
        inv = ShopInventory(
            cards=[],
            potions=[],
            relics=[None, None, None],
            remove_cost=50,
        )
        candidates = list_shop_candidates(inv, ironclad)
        remove_actions = [c for c in candidates if c.startswith("remove:")]
        assert len(remove_actions) == len(set(ironclad.deck))

    def test_cap_limits_remove_candidates(self, ironclad):
        from sts_agent.strategy.shop_eval import ShopInventory, list_shop_candidates

        ironclad.gold = 500
        for i in range(12):
            ironclad.add_card(f"Card{i}")
        inv = ShopInventory(
            cards=[],
            potions=[],
            relics=[None, None, None],
            remove_cost=50,
        )
        candidates = list_shop_candidates(
            inv, ironclad, max_remove_candidates=3,
        )
        remove_actions = [c for c in candidates if c.startswith("remove:")]
        assert len(remove_actions) == 3


class TestPickCardDeterminismWithCache:
    def test_repeat_pick_uses_cache_without_changing_choice(self, ironclad):
        """Cache must not change card-pick decisions."""
        fake_dist = _mock_dist()
        upcoming = [("easy", "jaw_worm"), ("easy", "cultist")]
        choices = ["Anger", "Bash", "Defend"]

        agent = SimStrategyAgent(
            max_encounters_to_sim=2, sim_nodes=50, sim_sims=50, seed=7,
        )
        with patch(
            "sts_agent.strategy.simulate._probe_encounter_uncached",
            return_value=fake_dist,
        ):
            pick_first = agent.pick_card(
                ironclad, choices, upcoming, seed=7000,
            )
            mcts_after_first = agent.probe_stats["mcts_calls"]
            pick_second = agent.pick_card(
                ironclad, choices, upcoming, seed=7000,
            )

        assert pick_first == pick_second
        assert agent.probe_stats["cache_hits"] > 0
        assert agent.probe_stats["mcts_calls"] == mcts_after_first
