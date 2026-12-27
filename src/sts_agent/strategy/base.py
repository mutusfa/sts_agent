"""Base strategy agent — random valid choice for every per-floor decision.

``BaseStrategyAgent`` owns one decision method per question the run loop asks
of strategy: which Neow blessing, which path through the map, which card to
take, what to do at a rest site, which event branch to walk, what to buy at
a shop, and which boss relic to keep.

The defaults are deliberately dumb: pick a uniformly random valid option.
Concrete subclasses (``SimStrategyAgent``, ``StrategyAgent``) override only
the methods they specialise.

Each agent owns a single ``RNG`` seeded at construction so that two
``BaseStrategyAgent(seed=42)`` instances produce identical sequences of
decisions.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

from sts_env.combat.rng import RNG
from sts_env.run import relics as relics_mod
from sts_env.run.rooms import RestChoice, RestResult, _best_upgrade_target
from sts_env.run.shop import (
    ShopInventory,
    buy_card,
    buy_potion,
    buy_relic,
    remove_worst_card,
)

if TYPE_CHECKING:
    from sts_env.run.character import Character
    from sts_env.run.encounter_queue import EncounterQueue
    from sts_env.run.events import EventSpec
    from sts_env.run.map import StSMap
    from sts_env.run.neow import NeowChoice, NeowOption

    from .probe_data import ProbeCache


def _normalize_map_edge(floor: int, edge: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(edge, tuple):
        return edge
    return floor + 1, edge


class BaseStrategyAgent:
    """Random-valid-option agent. Subclass and override to specialise."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = RNG(seed if seed is not None else 0)
        self._encounter_queue: EncounterQueue | None = None
        self._hallway_seen: list[str] = []
        self._elites_seen: list[str] = []
        self._run_seed: int | None = None
        self._sts_map: StSMap | None = None
        self._map_committed_path: list[tuple[int, int]] = []
        self.static_potion_costs: dict[str, float] | None = None

    @contextmanager
    def decision_budget(self, decision_type: str) -> Iterator[None]:
        """No-op budget for agents that do not enforce per-decision timeouts."""
        del decision_type
        yield

    def _current_map_position(
        self,
        character: Character,
    ) -> tuple[int, int] | None:
        """Return map (row, x) on the current act's map, or None if unknown."""
        return character.map_position

    def _probe_seed(self, character: Character) -> int:
        """Derive a deterministic probe seed from cached run seed and floor."""
        run_seed = self._run_seed if self._run_seed is not None else 0
        return run_seed * 1000 + character.floor

    def _branch_probe_config(self):
        from .map_routing import ProbeConfig

        return ProbeConfig(max_nodes=200, simulations=30)

    # ------------------------------------------------------------------
    # Encounter tracking (open-knowledge query support)
    # ------------------------------------------------------------------

    def set_encounter_tracking(
        self,
        encounter_queue: EncounterQueue,
        hallway_seen: list[str],
        elites_seen: list[str],
    ) -> None:
        """Store references to the orchestrator's encounter state.

        The orchestrator calls this once at run start.  Because *hallway_seen*
        and *elites_seen* are the **same list objects** the orchestrator appends
        to in-place, :meth:`get_possible_encounters` always reflects the latest
        state without the orchestrator needing to push updates.
        """
        self._encounter_queue = encounter_queue
        self._hallway_seen = hallway_seen
        self._elites_seen = elites_seen

    def get_possible_encounters(self) -> dict | None:
        """Compute possible remaining encounters from open knowledge.

        Returns ``None`` when encounter tracking has not been initialised
        (e.g. in unit tests that bypass the orchestrator).
        """
        if self._encounter_queue is None:
            return None
        return self._encounter_queue.possible_encounters(
            self._hallway_seen,
            self._elites_seen,
        )

    # ------------------------------------------------------------------
    # Neow's blessing
    # ------------------------------------------------------------------

    def pick_neow(self, options: list[NeowOption]) -> NeowChoice:
        """Pick a Neow blessing uniformly at random."""
        return self.rng.choice(options).choice

    # ------------------------------------------------------------------
    # Map route
    # ------------------------------------------------------------------

    def begin_map_run(
        self,
        sts_map: StSMap,
        seed: int,
    ) -> None:
        """Cache map state at run start for map-view and routing helpers."""
        self._run_seed = seed
        self._sts_map = sts_map
        self._map_committed_path = []

    def on_map_step(self, coord: tuple[int, int]) -> None:
        """Record a visited map coordinate for shop-count heuristics."""
        self._map_committed_path.append(coord)

    def pick_branch(
        self,
        sts_map: StSMap,
        character: Character,
        current: tuple[int, int] | None,
        seed: int,
    ) -> tuple[int, int]:
        """Pick the next map step at a fork using heuristic + probe weights.

        Pass ``current=None`` after Neow to choose the first map column.
        """
        from .map_routing import count_shops_visited, pick_fork_coord

        shops = (
            0
            if current is None
            else count_shops_visited(sts_map, self._committed_path())
        )
        return pick_fork_coord(
            sts_map,
            character,
            current,
            seed,
            self.rng,
            self._encounter_queue,
            shops_visited=shops,
            config=self._branch_probe_config(),
        )

    def _committed_path(self) -> list[tuple[int, int]]:
        return self._map_committed_path

    # ------------------------------------------------------------------
    # Card rewards
    # ------------------------------------------------------------------

    def pick_card(
        self,
        character: Character,
        card_choices: list[str],
        upcoming_encounters: list[tuple[str, str]],
        seed: int,
        *,
        sts_map: StSMap | None = None,
        current_position: tuple[int, int] | None = None,
    ) -> str | None:
        """Pick a random card from the offered choices (no skip).

        ``seed`` is accepted for compatibility with subclasses that drive
        deterministic per-encounter simulations; the base ignores it.
        """
        if not card_choices:
            return None
        return self.rng.choice(card_choices)

    # ------------------------------------------------------------------
    # Rest sites
    # ------------------------------------------------------------------

    def pick_rest_choice(
        self,
        character: Character,
        **kwargs: object,
    ) -> RestResult:
        """Pick REST or UPGRADE uniformly at random, filtered by relics.

        If UPGRADE is chosen, selects target via heuristic priority order.
        """
        allowed: list[RestChoice] = []
        if relics_mod.can_rest(character.relics):
            allowed.append(RestChoice.REST)
        if relics_mod.can_upgrade(character.relics):
            allowed.append(RestChoice.UPGRADE)
        if not allowed:
            return RestResult(choice=RestChoice.REST)
        choice: RestChoice = self.rng.choice(allowed)
        if choice == RestChoice.UPGRADE:
            target = _best_upgrade_target(character)
            if target is not None:
                return RestResult(choice=RestChoice.UPGRADE, card_upgraded=target)
        return RestResult(choice=RestChoice.REST)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def pick_event_choice(
        self,
        event: EventSpec,
        character: Character,
        *,
        extra_context: str = "",
        reset_budget: bool = True,
        **kwargs: object,
    ) -> int:
        """Pick a random event branch index.

        ``extra_context`` carries open-knowledge context for the current
        decision (e.g. Match and Keep pool composition or grid state).
        ``reset_budget`` is accepted for protocol compatibility and ignored
        by the base implementation.
        """
        if not event.choices:
            return 0
        return self.rng.randint(0, len(event.choices) - 1)

    # ------------------------------------------------------------------
    # Card removal
    # ------------------------------------------------------------------

    def pick_card_to_remove(
        self,
        character: Character,
        **kwargs: object,
    ) -> str | None:
        """Pick a random card to remove from the deck. None = skip.

        ``candidates`` (when the env passes it, e.g. Empty Cage) restricts the
        choice to eligible cards.
        """
        pool = list(kwargs.get("candidates") or character.deck)
        if not pool:
            return None
        return self.rng.choice(pool)

    def pick_card_to_transform(
        self,
        character: Character,
        **kwargs: object,
    ) -> str | None:
        """Pick a random card to transform. None = skip.

        ``candidates`` (when the env passes it, e.g. Astrolabe) restricts the
        choice to eligible cards.
        """
        pool = list(kwargs.get("candidates") or character.deck)
        if not pool:
            return None
        return self.rng.choice(pool)

    def pick_card_to_upgrade(
        self,
        character: Character,
        **kwargs: object,
    ) -> str | None:
        """Pick a card to upgrade via event (prefers non-upgraded). None = skip."""
        return _best_upgrade_target(character)

    # ------------------------------------------------------------------
    # Shops
    # ------------------------------------------------------------------

    def shop(self, inventory: ShopInventory, character: Character) -> None:
        """Heuristic shop visit: remove worst card, then buy affordable items."""
        for _ in range(20):
            acted = False

            if character.gold >= inventory.remove_cost and character.deck:
                if remove_worst_card(character):
                    acted = True
                    continue

            for i, (card_id, price) in enumerate(inventory.cards):
                if card_id and character.gold >= price:
                    buy_card(inventory, i, character)
                    acted = True
                    break
            if acted:
                continue

            for i, entry in enumerate(inventory.relics):
                if entry is not None and character.gold >= entry[1]:
                    buy_relic(inventory, i, character)
                    acted = True
                    break
            if acted:
                continue

            for i, (potion_id, price) in enumerate(inventory.potions):
                if (
                    potion_id
                    and character.gold >= price
                    and len(character.potions) < character.max_potion_slots
                ):
                    buy_potion(inventory, i, character)
                    acted = True
                    break

            if not acted:
                break

    # ------------------------------------------------------------------
    # Boss relic reward
    # ------------------------------------------------------------------

    def pick_boss_relic(
        self,
        character: Character,
        choices: list[str],
    ) -> str | None:
        """Pick a random boss relic from the offered list."""
        if not choices:
            return None
        return self.rng.choice(choices)

    def resolve_potion_costs(
        self,
        character: Character,
        upcoming: list[tuple[str, str]],
        seed: int,
        *,
        possible_encounters: dict | None = None,
        probe_cache: ProbeCache | None = None,
        rollout_mode: str = "heuristic",
        detail_out: dict[str, object] | None = None,
    ) -> dict[str, float]:
        """Resolve virtual HP costs for strategy probes and combat injection.

        Returns an empty dict when the bag is empty.  When
        :attr:`static_potion_costs` is set, filters to held potions.
        Otherwise delegates to :func:`evaluate_potions` (whose internal
        probes stay cost-free).
        """
        if not character.potions:
            return {}
        if self.static_potion_costs is not None:
            held = set(character.potions)
            return {p: c for p, c in self.static_potion_costs.items() if p in held}
        from .evaluate_potions import evaluate_potions

        return evaluate_potions(
            character,
            upcoming,
            seed,
            possible_encounters=possible_encounters,
            probe_cache=probe_cache,
            rollout_mode=rollout_mode,
            detail_out=detail_out,
        )

    def pick_potion_to_discard(
        self,
        character: Character,
        new_potion: str,
        **kwargs: object,
    ) -> str:
        """Choose which potion to discard when the bag is full.

        Uses evaluate_potions to estimate the value of each potion, then
        drops the least valuable one.  Falls back to declining the new potion
        if evaluation fails or returns empty costs.
        """
        all_candidates = list(character.potions) + [new_potion]
        if len(all_candidates) <= character.max_potion_slots:
            # Shouldn't happen — bag not actually full. Accept the new one.
            return new_potion

        # Try to evaluate potion costs
        try:
            from .evaluate_potions import (
                _eval_single,
                _select_targets,
                evaluate_potions,
            )

            targets = _select_targets([], None)
            costs = evaluate_potions(character, [], 0)
            costs[new_potion] = _eval_single(character, new_potion, targets, 0)
        except Exception:
            costs = {}

        # Find the least valuable candidate
        worst = min(all_candidates, key=lambda p: costs.get(p, 0.0))
        return worst
