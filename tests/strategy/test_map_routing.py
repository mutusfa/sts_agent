"""Tests for map path scoring and presentation."""

from __future__ import annotations

import copy

import pytest

from sts_env.combat.rng import RNG
from sts_env.run.character import Character
from sts_env.run.map import MapNode, RoomType, StSMap

from sts_agent.strategy.map_routing import (
    ELITE_PENALTY,
    EVENT_VALUE,
    FIRST_SHOP_VALUE,
    MONSTER_VALUE,
    MapViewError,
    REST_VALUE,
    TREASURE_VALUE,
    build_scored_map_view,
    count_shops_visited,
    enumerate_forward_paths,
    format_map_view,
    linear_scenario_map,
    pick_fork_coord,
    ProbeConfig,
    room_heuristic_value,
    room_reward_gold_ev,
    score_path,
    top_paths,
)


def _make_fork_map() -> StSMap:
    """Floor 0 fork: left path has elite, right path has rest."""
    nodes = {
        0: [MapNode(floor=0, x=0, room_type=RoomType.MONSTER,
                     edges=[(1, 0), (1, 1)])],
        1: [
            MapNode(floor=1, x=0, room_type=RoomType.ELITE,
                     edges=[(2, 0)]),
            MapNode(floor=1, x=1, room_type=RoomType.REST,
                     edges=[(2, 0)]),
        ],
        2: [MapNode(floor=2, x=0, room_type=RoomType.MONSTER,
                     edges=[(3, 0)])],
        3: [MapNode(floor=3, x=0, room_type=RoomType.BOSS, edges=[])],
    }
    return StSMap(nodes=nodes, seed=1)


class TestRoomRewardGoldEv:
    def test_monster_baseline_positive(self):
        assert room_reward_gold_ev(RoomType.MONSTER) > 0

    def test_elite_exceeds_monster(self):
        monster = room_reward_gold_ev(RoomType.MONSTER)
        elite = room_reward_gold_ev(RoomType.ELITE)
        assert elite > monster

    def test_elite_heuristic_is_ratio_minus_penalty(self):
        ratio = (
            room_reward_gold_ev(RoomType.ELITE)
            / room_reward_gold_ev(RoomType.MONSTER)
        )
        expected = ratio - ELITE_PENALTY
        assert room_heuristic_value(RoomType.ELITE, shops_visited=0) == pytest.approx(
            expected
        )


class TestRoomHeuristicValue:
    def test_monster_is_one(self):
        assert room_heuristic_value(RoomType.MONSTER, shops_visited=0) == MONSTER_VALUE

    def test_rest_and_event(self):
        assert room_heuristic_value(RoomType.REST, shops_visited=0) == REST_VALUE
        assert room_heuristic_value(RoomType.EVENT, shops_visited=0) == EVENT_VALUE

    def test_treasure_scores_zero(self):
        assert room_heuristic_value(RoomType.TREASURE, shops_visited=0) == TREASURE_VALUE

    def test_first_shop_bonus(self):
        assert room_heuristic_value(RoomType.SHOP, shops_visited=0) == FIRST_SHOP_VALUE
        assert room_heuristic_value(RoomType.SHOP, shops_visited=1) == 0

    def test_boss_scores_zero(self):
        assert room_heuristic_value(RoomType.BOSS, shops_visited=0) == 0


class TestPathScoring:
    def test_elite_path_scores_higher_than_rest_path(self):
        sts_map = _make_fork_map()
        paths = enumerate_forward_paths(sts_map, (0, 0))
        elite_path = next(p for p in paths if any(
            sts_map.get_node(f, x).room_type == RoomType.ELITE
            for f, x in p
        ))
        rest_path = next(p for p in paths if any(
            sts_map.get_node(f, x).room_type == RoomType.REST
            for f, x in p
        ))
        assert score_path(sts_map, elite_path, shops_visited=0) > score_path(
            sts_map, rest_path, shops_visited=0
        )

    def test_top_paths_returns_at_most_three(self):
        sts_map = _make_fork_map()
        scored = top_paths(sts_map, (0, 0), shops_visited=0, k=3)
        assert 1 <= len(scored) <= 3
        scores = [p.score for p in scored]
        assert scores == sorted(scores, reverse=True)


class TestLinearScenarioMap:
    def test_single_path_is_scored(self):
        encounters = [
            ("easy", "cultist"),
            ("hard", "jaw_worm"),
            ("elite", "gremlin_nob"),
            ("boss", "hexaghost"),
        ]
        sts_map = linear_scenario_map(encounters, seed=42)
        char = Character.ironclad()
        char.floor = 2
        char.map_x = 0
        view = build_scored_map_view(sts_map, char, (1, 0))
        assert "Top 3 paths to boss:" in view
        assert "Path A" in view

    def test_only_one_forward_path(self):
        encounters = [("easy", "a"), ("easy", "b"), ("boss", "c")]
        sts_map = linear_scenario_map(encounters, seed=1)
        paths = enumerate_forward_paths(sts_map, (0, 0))
        assert len(paths) == 1
        assert paths[0] == [(0, 0), (1, 0), (2, 0)]


class TestBuildScoredMapView:
    def test_wraps_scored_view_in_fence(self):
        sts_map = _make_fork_map()
        char = Character.ironclad()
        char.floor = 1
        char.map_x = 0
        view = build_scored_map_view(sts_map, char, (0, 0))
        assert view.startswith("```text\n")
        assert view.endswith("\n```")
        assert "Top 3 paths to boss:" in view

    def test_raises_when_no_forward_paths(self):
        sts_map = _make_fork_map()
        char = Character.ironclad()
        with pytest.raises(MapViewError, match="no scored forward paths"):
            build_scored_map_view(sts_map, char, (99, 99))


class TestFormatMapView:
    def test_contains_top_paths_header(self):
        sts_map = _make_fork_map()
        char = Character.ironclad()
        char.floor = 1
        char.map_x = 0
        scored = top_paths(sts_map, (0, 0), shops_visited=0, k=3)
        view = format_map_view(sts_map, char, (0, 0), scored)
        assert "Top 3 paths to boss:" in view
        assert "Path A" in view
        assert "elites:" in view or "rests:" in view

    def test_shows_current_position(self):
        sts_map = _make_fork_map()
        char = Character.ironclad()
        char.floor = 2
        char.map_x = 0
        node = sts_map.get_node(1, 0)
        assert node is not None
        scored = top_paths(sts_map, (1, 0), shops_visited=0, k=1)
        view = format_map_view(sts_map, char, (1, 0), scored)
        assert "floor 2" in view
        assert "[E]" in view


class TestShopsVisited:
    def test_counts_shop_nodes_on_path(self):
        nodes = {
            0: [MapNode(floor=0, x=0, room_type=RoomType.SHOP, edges=[(1, 0)])],
            1: [MapNode(floor=1, x=0, room_type=RoomType.MONSTER, edges=[])],
        }
        sts_map = StSMap(nodes=nodes, seed=1)
        assert count_shops_visited(sts_map, [(0, 0)]) == 1
        assert count_shops_visited(sts_map, [(0, 0), (1, 0)]) == 1


class TestPickForkCoord:
    def test_post_neow_picks_valid_floor0_column(self):
        sts_map = _make_fork_map()
        char = Character.ironclad()
        rng = RNG(0)
        picked = pick_fork_coord(
            sts_map, char, None, seed=1, rng=rng, encounter_queue=None,
        )
        assert picked[0] == 0
        node = sts_map.get_node(*picked)
        assert node is not None

    def test_fork_at_crossroad_picks_valid_edge(self):
        sts_map = _make_fork_map()
        char = Character.ironclad()
        rng = RNG(0)
        picked = pick_fork_coord(
            sts_map, char, (0, 0), seed=1, rng=rng, encounter_queue=None,
        )
        assert picked in {(1, 0), (1, 1)}

    def test_low_hp_prefers_rest_branch(self):
        sts_map = _make_fork_map()
        char = Character(player_hp=10, player_max_hp=80)
        rng = RNG(0)
        picked = pick_fork_coord(
            sts_map, char, (0, 0), seed=42, rng=rng, encounter_queue=None,
            config=ProbeConfig(max_nodes=100, simulations=30),
        )
        assert picked == (1, 1)
