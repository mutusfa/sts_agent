"""Shared helpers for tests that need a scored map context."""

from __future__ import annotations

from sts_env.run.character import Character


def begin_linear_map(agent, seed: int = 1) -> None:
    """Register a single-path map so scored map_view can be built in tests."""
    from sts_env.run.scenarios import act1_encounters

    from sts_agent.strategy.map_routing import linear_scenario_map

    agent.begin_map_run(linear_scenario_map(act1_encounters(seed), seed), seed)


def ironclad_on_linear_map(floor: int = 3) -> Character:
    """Ironclad with floor/map_x set for linear map position lookup."""
    char = Character.ironclad()
    char.floor = floor
    char.map_x = 0
    return char


def _normalize_map_edge(floor: int, edge: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(edge, tuple):
        return edge
    return floor + 1, edge


def walk_map(agent, sts_map, character, seed: int) -> list[tuple[int, int]]:
    """Walk *sts_map* using ``agent.pick_branch`` (``None`` for the first step)."""
    agent.begin_map_run(sts_map, seed)
    path: list[tuple[int, int]] = []
    current = agent.pick_branch(sts_map, character, None, seed)
    if not sts_map.get_node(*current):
        return path
    path.append(current)
    while True:
        f, x = current
        node = sts_map.get_node(f, x)
        if node is None or not node.edges:
            break
        if len(node.edges) == 1:
            next_coord = _normalize_map_edge(f, node.edges[0])
        else:
            next_coord = agent.pick_branch(sts_map, character, current, seed)
        path.append(next_coord)
        current = next_coord
    return path
