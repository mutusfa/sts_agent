"""LLM-based strategy agent for card reward decisions.

Uses dspy.ReActV2 to give the LLM simulation tools for evaluating card choices,
with a configurable timeout and deterministic forced-pick fallback.

Architecture
------------
::

    Character state + card choices + upcoming encounters + map view
        │
        ▼
    dspy.ReActV2 (thought → tool call → observation loop)
        │  tools: simulate_upcoming, try_card
        │  budget: 5 min (tools raise TimeoutError when exceeded)
        ▼
    Extracted pick (card_id or "skip")
        │
        ▼
    Validate against choices → forced-pick fallback on any failure

Public API
----------
StrategyAgent   — main agent class
configure_lm    — set up the z.ai / OpenAI-compatible LM
ensure_lm       — lazy init helper
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import dspy
import mlflow
from pydantic import BaseModel
from dotenv import load_dotenv

from sts_env.run.character import Character
from sts_env.run.rooms import RestChoice, RestResult

from .base import BaseStrategyAgent
from .shop_eval import (
    execute_shop_action,
    format_shop_inventory,
    parse_shop_actions,
)
from .simulate import (
    SimDistribution,
    get_encounter_pool,
    probe_after_rest,
    probe_encounter,
    probe_with_card,
    probe_with_relic,
    probe_with_upgrade,
    probe_without_card,
)

if TYPE_CHECKING:
    from sts_env.run.map import StSMap
    from sts_env.run.events import EventSpec
    from sts_env.run.shop import ShopInventory

import dataclasses

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Card spec model
# ---------------------------------------------------------------------------


# Derive numeric effect field names directly from CardSpec: int fields whose
# default is exactly 0 (excludes hits=1, booleans False==0, cost with no default).
def _derive_effect_fields() -> tuple[str, ...]:
    from sts_env.combat.cards import CardSpec

    return tuple(
        f.name
        for f in dataclasses.fields(CardSpec)
        if f.default == 0 and not isinstance(f.default, bool)
    )


_EFFECT_FIELDS = _derive_effect_fields()


class CardInfo(BaseModel):
    """Structured card spec for LLM consumption."""

    card_id: str
    cost: int
    card_type: str  # "attack" | "skill" | "power" | "curse" | "status"
    rarity: str  # "basic" | "common" | "uncommon" | "rare" | "special"
    target: str  # "single_enemy" | "all_enemies" | "none"
    effects: dict[str, int]  # non-zero base declarative fields; hits shown only when >1
    upgrade: dict[str, int]  # upgrade deltas (empty = not upgradeable)
    exhausts: bool
    # TODO: Replace raw Python source with English docstrings for custom handlers.
    #   Need to figure out how to represent scaling effects (e.g. Juggernaut/Juggernaut+
    #   damage, Rampage accumulator) concisely. Raw code always works as a fallback
    #   since the LLM can reason over it, but it's token-heavy.
    custom_code: str | None  # source of custom handler if present, else None


def _card_info(card_id: str) -> CardInfo:
    """Build a :class:`CardInfo` from the sts_env card registry."""
    from sts_env.combat.cards import get_spec

    spec = get_spec(card_id)

    effects: dict[str, int] = {}
    for field_name in _EFFECT_FIELDS:
        val = getattr(spec, field_name, 0)
        if val:
            effects[field_name] = int(val)
    if spec.hits > 1:
        effects["hits"] = spec.hits
    if spec.innate:
        effects["innate"] = 1

    custom_code: str | None = None
    if spec.custom is not None:
        custom_code = inspect.getsource(spec.custom)

    return CardInfo(
        card_id=card_id,
        cost=spec.cost,
        card_type=spec.card_type.name.lower(),
        rarity=spec.rarity.name.lower(),
        target=spec.target.name.lower(),
        effects=effects,
        upgrade=dict(spec.upgrade),
        exhausts=spec.exhausts,
        custom_code=custom_code,
    )


# ---------------------------------------------------------------------------
# Environment / API key
# ---------------------------------------------------------------------------

_ENV_PATH = Path(__file__).resolve().parent.parent.parent / ".env"


load_dotenv(dotenv_path=_ENV_PATH)


# ---------------------------------------------------------------------------
# LM configuration
# ---------------------------------------------------------------------------

DEEPSEEK_API_BASE = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_TIMEOUT = 300  # seconds (5 min)

_lm_configured = False


def configure_lm(
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    api_base: str = DEEPSEEK_API_BASE,
) -> dspy.LM:
    """Configure the dspy language model.

    Parameters
    ----------
    model:
        Model name forwarded to the provider (default ``"deepseek-v4-flash"``).
    api_key:
        API key.  Falls back to ``DEEPSEEK_API_KEY`` env var.
    api_base:
        OpenAI-compatible base URL.

    Returns
    -------
    The configured :class:`dspy.LM` instance.
    """
    global _lm_configured
    key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY not found. Set it in sts_agent/.env or as an env var."
        )
    lm = dspy.LM(f"openai/{model}", api_key=key, api_base=api_base)
    dspy.configure(lm=lm)
    _lm_configured = True
    return lm


def ensure_lm() -> None:
    """Configure the LM with defaults on first use."""
    if not _lm_configured:
        configure_lm()


# ---------------------------------------------------------------------------
# Simulation tools (LLM-callable)
# ---------------------------------------------------------------------------


def _format_dist(label: str, dist: SimDistribution) -> str:
    """Render a :class:`SimDistribution` as a compact string for the LLM."""
    exp_dmg = dist.expected_damage
    parts = [
        label,
        f"damage_taken={dist.damage_spread}",
        f"final_hp={dist.start_hp - exp_dmg:.0f}±{dist.std_score:.0f}/{dist.max_hp}",
    ]
    if dist.max_hp_gained_mean > 0:
        parts.insert(2, f"max_hp_gained={dist.max_hp_gained_spread}")
    return " | ".join(parts)


def _probe_encounter(
    sim_fn: Callable,
    room_type: str,
    encounter_id: str,
    seed: int,
    label_prefix: str,
    max_nodes: int,
    base_simulations: int = 100,
    act: int = 1,
) -> str:
    """Run probe(s) and return formatted results for a pool or specific encounter.

    Parameters
    ----------
    sim_fn:
        Callable with signature ``(enc_type, enc_id, seed, n_sims) -> SimDistribution``.
        Should close over ``character`` (and any deck mutations) and ``max_nodes``.
    room_type:
        Room type from the map (used as pool key when *encounter_id* is empty).
    encounter_id:
        Specific enemy ID, pool key (e.g. ``"monster"``, ``"elite"``), or empty.
    seed:
        RNG seed for pool sampling and each probe.
    label_prefix:
        Human-readable prefix for result lines (e.g. ``"Baseline"``, ``"With Anger"``).
    max_nodes:
        MCTS node budget forwarded to each probe.
    base_simulations:
        Rollout count used for each enemy in the pool path (default 100).
        Specific encounters always use 300 rollouts for higher accuracy.
    act:
        Act whose pools resolve pool references (``character.act``).

    Returns
    -------
    Formatted string — multi-line for pool probes, single-line for specific.
    """
    import random as _random

    pool = get_encounter_pool(room_type, encounter_id, act=act)
    if pool is not None:
        pool_label = encounter_id if encounter_id else room_type
        rng = _random.Random(seed)
        sample = rng.sample(pool, min(5, len(pool)))
        lines = [
            f"{label_prefix} — {pool_label} pool — {len(sample)} of {len(pool)} sampled:"
        ]
        for enc_type, enc_id in sample:
            dist = sim_fn(enc_type, enc_id, seed, base_simulations)
            lines.append("  " + _format_dist(f"{label_prefix} ({enc_id})", dist))
        return "\n".join(lines)
    else:
        dist = sim_fn(room_type, encounter_id, seed, 3 * base_simulations)
        return _format_dist(f"{label_prefix} ({encounter_id})", dist)


def _format_possible_encounters(data: dict | None) -> str:
    """Format possible_encounters dict as a human-readable string for the LLM."""
    if data is None:
        return "(encounter tracking not available)"
    lines = []
    if data.get("monster_weak"):
        lines.append(f"weak: {data['monster_weak']}")
    lines.append(f"strong: {data.get('monster_strong', [])}")
    lines.append(f"elite: {data.get('elite', [])}")
    lines.append(f"boss: {data.get('boss', '?')}")
    return "\n".join(lines)


def _format_potion_value(
    character: Character,
    potion_id: str,
    *,
    seed: int,
    possible_encounters: dict | None = None,
    sim_log: list[str] | None = None,
) -> str:
    """Estimate standalone HP value of a potion for LLM tool responses."""
    from .evaluate_potions import _eval_single, _select_targets
    from .shop_eval import encounters_for_shop_probes

    encounters = encounters_for_shop_probes(possible_encounters)
    targets = _select_targets(encounters, possible_encounters)
    value = _eval_single(character, potion_id, targets, seed)
    msg = f"Potion {potion_id}: estimated HP value {value:.1f}"
    if sim_log is not None:
        sim_log.append(msg)
    return msg


def _make_tools(
    character: Character,
    budget_checker: Callable[[], None],
    *,
    max_simulations: int = 100,
    max_nodes: int = 1000,
    sim_log: list[str] | None = None,
    possible_encounters: dict | None = None,
    # Legacy parameter — accepted but ignored so existing call sites that still
    # pass seed= as a keyword don't break before they are updated.
    seed: int | None = None,
) -> list:
    """Create simulation tool callables bound to the current decision context.

    Returns all six tools so the LLM can use whichever are relevant:
    ``simulate_upcoming``, ``try_card``, ``try_upgrade``, ``try_remove_card``,
    ``try_rest``, ``try_potion``.

    Each tool checks the remaining time budget before running a simulation.
    When budget is exhausted the tool returns a message instead of raising, so
    the LLM gets one final iteration to make a decision from collected results.

    Parameters
    ----------
    character:
        Character state (deep-copied by simulate helpers).
    budget_checker:
        Callable that returns None if budget remains, or raises TimeoutError.
    max_simulations:
        MCTS rollouts per tool call.
    max_nodes:
        MCTS node-expansion budget per tool call.
    sim_log:
        Optional list that accumulates formatted simulation results, so
        the final-decision prompt can include all prior results.
    """
    import random as _random

    _seed = _random.randint(0, 2**31)

    _BUDGET_MSG = (
        "SIMULATION BUDGET EXHAUSTED — no more simulations available. "
        "Make your pick now based on the results you already have."
    )

    def simulate_upcoming(room_type: str, encounter_id: str = "") -> str:
        """Simulate an upcoming encounter with the current deck.

        When encounter_id is empty or a pool name ('monster', 'elite', 'boss'), probes
        up to 5 randomly sampled enemies from that pool (100 sims each) and reports
        each result separately. When encounter_id is a specific enemy, runs 300 sims
        for a more accurate result.

        Args:
            room_type: Room type read from the map view — one of 'monster', 'elite', 'boss'.
            encounter_id: Optional specific encounter ID from possible_encounters
                (e.g. 'Lagavulin', 'cultist', 'hexaghost'). If empty or a pool name,
                probes the full pool.
        Returns:
            Human-readable simulation result(s).
        """
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        def _sim_enc(et: str, ei: str, s: int, n: int) -> SimDistribution:
            return probe_encounter(
                character, et, ei, s, max_nodes=max_nodes, simulations=n
            )

        formatted = _probe_encounter(
            _sim_enc,
            room_type,
            encounter_id,
            _seed,
            "Baseline",
            max_nodes,
            max_simulations,
            act=character.act,
        )
        if sim_log is not None:
            sim_log.append(formatted)
        return formatted

    def try_card(card_id: str, room_type: str, encounter_id: str = "") -> str:
        """Simulate an encounter with a hypothetical card added to the deck.

        When encounter_id is empty or a pool name, probes up to 5 pool enemies
        (100 sims each). When encounter_id is specific, runs 300 sims.

        Args:
            card_id: The card ID to evaluate (one of the reward choices).
            room_type: Room type read from the map view — one of 'monster', 'elite', 'boss'.
            encounter_id: Optional specific encounter ID from possible_encounters
                (e.g. 'Lagavulin', 'cultist', 'hexaghost'). If empty or a pool name,
                probes the full pool.
        Returns:
            Human-readable simulation result(s) for the card + encounter(s).
        """
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        def _sim_card(et: str, ei: str, s: int, n: int) -> SimDistribution:
            return probe_with_card(
                character, card_id, et, ei, s, max_nodes=max_nodes, simulations=n
            )

        formatted = _probe_encounter(
            _sim_card,
            room_type,
            encounter_id,
            _seed,
            f"With {card_id}",
            max_nodes,
            max_simulations,
            act=character.act,
        )
        if sim_log is not None:
            sim_log.append(formatted)
        return formatted

    def try_upgrade(card_id: str, room_type: str, encounter_id: str = "") -> str:
        """Simulate an encounter with a card upgraded in the deck.

        Replaces the first unupgraded copy of card_id with its upgraded version
        (card_id + '+') and runs a simulation.

        When encounter_id is empty or a pool name, probes up to 5 pool enemies
        (100 sims each). When encounter_id is specific, runs 300 sims.

        Args:
            card_id: Card to upgrade (must be upgradeable — no '+' suffix).
            room_type: Room type read from the map view — one of 'monster', 'elite', 'boss'.
            encounter_id: Optional specific encounter ID from possible_encounters.
                If empty or a pool name, probes the full pool.
        Returns:
            Human-readable simulation result(s) for the upgraded deck.
        """
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        def _sim_upgrade(et: str, ei: str, s: int, n: int) -> SimDistribution:
            return probe_with_upgrade(
                character, card_id, et, ei, s, max_nodes=max_nodes, simulations=n
            )

        formatted = _probe_encounter(
            _sim_upgrade,
            room_type,
            encounter_id,
            _seed,
            f"With {card_id}+",
            max_nodes,
            max_simulations,
            act=character.act,
        )
        if sim_log is not None:
            sim_log.append(formatted)
        return formatted

    def try_remove_card(card_id: str, room_type: str, encounter_id: str = "") -> str:
        """Simulate an encounter with a card removed from the deck.

        When encounter_id is empty or a pool name, probes up to 5 pool enemies
        (100 sims each). When encounter_id is specific, runs 300 sims.

        Args:
            card_id: The card ID to remove from the deck.
            room_type: Room type read from the map view — one of 'monster', 'elite', 'boss'.
            encounter_id: Optional specific encounter ID from possible_encounters
                (e.g. 'Lagavulin', 'cultist', 'hexaghost'). If empty or a pool name,
                probes the full pool.
        Returns:
            Human-readable simulation result(s) for the deck without that card.
        """
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        def _sim_remove(et: str, ei: str, s: int, n: int) -> SimDistribution:
            return probe_without_card(
                character, card_id, et, ei, s, max_nodes=max_nodes, simulations=n
            )

        formatted = _probe_encounter(
            _sim_remove,
            room_type,
            encounter_id,
            _seed,
            f"Without {card_id}",
            max_nodes,
            max_simulations,
            act=character.act,
        )
        if sim_log is not None:
            sim_log.append(formatted)
        return formatted

    def try_rest(room_type: str, encounter_id: str = "") -> str:
        """Simulate an upcoming encounter after resting (healing 30% of max HP).

        Use this to evaluate how much resting improves your survivability compared
        to the baseline (simulate_upcoming). The simulation starts with the
        post-heal HP rather than your current HP.

        When encounter_id is empty or a pool name, probes up to 5 pool enemies
        (100 sims each). When encounter_id is specific, runs 300 sims.

        Args:
            room_type: Room type read from the map view — one of 'monster', 'elite', 'boss'.
            encounter_id: Optional specific encounter ID from possible_encounters
                (e.g. 'Lagavulin', 'cultist', 'hexaghost'). If empty or a pool name,
                probes the full pool.
        Returns:
            Human-readable simulation result(s) after healing.
        """
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        def _sim_rest(et: str, ei: str, s: int, n: int) -> SimDistribution:
            return probe_after_rest(
                character, et, ei, s, max_nodes=max_nodes, simulations=n
            )

        formatted = _probe_encounter(
            _sim_rest,
            room_type,
            encounter_id,
            _seed,
            "After rest",
            max_nodes,
            max_simulations,
            act=character.act,
        )
        if sim_log is not None:
            sim_log.append(formatted)
        return formatted

    def try_potion(potion_id: str) -> str:
        """Estimate HP value of having a potion for upcoming fights."""
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        return _format_potion_value(
            character,
            potion_id,
            seed=_seed,
            possible_encounters=possible_encounters,
            sim_log=sim_log,
        )

    return [
        simulate_upcoming,
        try_card,
        try_upgrade,
        try_remove_card,
        try_rest,
        try_potion,
    ]


def _make_shop_tools(
    character: Character,
    budget_checker: Callable[[], None],
    *,
    max_simulations: int = 100,
    max_nodes: int = 1000,
    sim_log: list[str] | None = None,
    possible_encounters: dict | None = None,
) -> list:
    """Shop-specific simulation tools plus the standard decision tools."""
    import random as _random

    _seed = _random.randint(0, 2**31)
    _BUDGET_MSG = (
        "SIMULATION BUDGET EXHAUSTED — no more simulations available. "
        "Make your pick now based on the results you already have."
    )

    base_tools = _make_tools(
        character,
        budget_checker,
        max_simulations=max_simulations,
        max_nodes=max_nodes,
        sim_log=sim_log,
        possible_encounters=possible_encounters,
    )
    simulate_upcoming, try_card, try_upgrade, try_remove_card, try_rest, try_potion = (
        base_tools
    )

    def try_shop_card(card_id: str, room_type: str, encounter_id: str = "") -> str:
        """Simulate buying a shop card (same as try_card)."""
        return try_card(card_id, room_type, encounter_id)

    def try_shop_remove(card_id: str, room_type: str, encounter_id: str = "") -> str:
        """Simulate removing a deck card at the shop (same as try_remove_card)."""
        return try_remove_card(card_id, room_type, encounter_id)

    def try_shop_relic(relic_id: str, room_type: str, encounter_id: str = "") -> str:
        """Simulate buying a shop relic and fighting an upcoming encounter."""
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        def _sim_relic(et: str, ei: str, s: int, n: int) -> SimDistribution:
            return probe_with_relic(
                character,
                relic_id,
                et,
                ei,
                s,
                max_nodes=max_nodes,
                simulations=n,
            )

        formatted = _probe_encounter(
            _sim_relic,
            room_type,
            encounter_id,
            _seed,
            f"With relic {relic_id}",
            max_nodes,
            max_simulations,
            act=character.act,
        )
        if sim_log is not None:
            sim_log.append(formatted)
        return formatted

    def try_shop_potion(potion_id: str) -> str:
        """Estimate HP value of buying a potion for upcoming fights."""
        try:
            budget_checker()
        except TimeoutError:
            return _BUDGET_MSG

        return _format_potion_value(
            character,
            potion_id,
            seed=_seed,
            possible_encounters=possible_encounters,
            sim_log=sim_log,
        )

    return [
        simulate_upcoming,
        try_card,
        try_upgrade,
        try_remove_card,
        try_rest,
        try_potion,
        try_shop_card,
        try_shop_remove,
        try_shop_relic,
        try_shop_potion,
    ]


# ---------------------------------------------------------------------------
# dspy signature
# ---------------------------------------------------------------------------


class StandardContext(dspy.Signature):
    """Baseline inputs shared by every strategy LLM signature.

    Values come from ``character.summary()``, the ASCII map renderer, and
    ``_format_possible_encounters``.     Simulation tools (``simulate_upcoming``, ``try_card``, ``try_upgrade``,
    ``try_remove_card``, ``try_rest`` depending on the decision) are wired at
    runtime by the agent; they are not fields on this signature.

    When a human expert would have extra information the model lacks, event
    decisions expose a ``missing_context`` output on :class:`EventPickSignature`
    so we can iterate on context design.
    """

    character_state: str = dspy.InputField(
        desc=(
            "Single-line run state from character.summary(): HP (current/max), "
            "Gold, Floor, Deck as card IDs, Potions, Relics."
        )
    )
    map_view: str = dspy.InputField(
        desc=(
            "Top paths to boss from current position with room-type sequences "
            "and elite/rest/event/shop counts. "
            "Pass 'monster', 'elite', or 'boss' (and 'event' where tools allow) "
            "as room_type to simulation tools based on what you see ahead."
        )
    )
    possible_encounters: str = dspy.InputField(
        desc=(
            "Encounters still possible from the queue. "
            "Format: 'weak: [ids], strong: [ids], elite: [ids], boss: id'. "
            "Use these IDs as the encounter_id argument in simulation tools "
            "to target specific enemies."
        )
    )
    deck_cards: list[str] = dspy.InputField(
        desc="Full list of card IDs in your deck (may contain duplicates)."
    )


class CardPickSignature(StandardContext):
    """You are a Slay the Spire strategy expert deciding which card to pick from combat rewards.

    Analyze the card choices using simulation tools to evaluate how each card
    performs in upcoming encounters. Pick the card that best improves survivability.

    If no card meaningfully helps, or the deck is already efficient, skip.

    Card evaluation priorities for Ironclad:
    1. Survivability — survive the encounter, minimize damage taken.
    2. Max HP gains — Feed is extremely valuable.
    3. Deck synergy — attack density, block consistency.
    4. Upcoming difficulty — elites and boss need stronger cards.

    Simulation tools accept an optional encounter_id to target a specific enemy.
    Use the possible_encounters field to see which encounters are still possible.

    Map symbols: M=monster, E=elite, B=boss, R=rest, ?=event, $=shop, T=treasure.
    Current position is marked with @ in the map view. Upcoming reachable rooms
    are shown with their type symbol (M/E/B/R/?/$/ T). Use M→'monster',
    E→'elite', B→'boss' as the room_type argument to simulation tools.
    """

    # TODO: Consider including full deck composition here for deck synergy reasoning.
    #   Current design relies on simulation tools to evaluate synergy empirically.
    #   Will validate with ablation studies (with/without deck info) before committing.
    card_choices: list[CardInfo] = dspy.InputField(
        desc="Cards offered as reward — each carries full spec, upgrade deltas, and custom handler code if any"
    )
    pick: str = dspy.OutputField(
        desc="Exact card ID to pick from the choices, or 'skip' to skip all rewards"
    )


# ---------------------------------------------------------------------------
# Event decision signature
# ---------------------------------------------------------------------------


class EventPickSignature(StandardContext):
    """You are a Slay the Spire strategy expert making an event choice.

    You are at an event and must choose one of the presented options.  Each
    choice describes its effect.  Evaluate based on:

    1. HP ratio — low HP means avoid risky choices; high HP means you can
       afford max-HP costs or damage.
    2. Gold — some choices cost gold; consider if the reward is worth it.
    3. Deck state — does your deck benefit from card removal / upgrade / add?
    4. Upcoming difficulty — how much HP do you need for remaining floors?
    5. Relics — some relics synergise with certain outcomes.

    Use simulation tools to evaluate your deck's strength against upcoming
    encounters if that helps weigh the trade-off.

    Map symbols: M=monster, E=elite, B=boss, R=rest, ?=event, $=shop, T=treasure.
    Current position is marked with @ in the map view.
    """

    event_description: str = dspy.InputField(desc="Narrative description of the event.")
    event_choices: list[str] = dspy.InputField(
        desc="Ordered list of choice labels. Pick by index (0-based)."
    )
    event_encounters: list[str] = dspy.InputField(
        desc=(
            "Encounter IDs the agent may face if a combat-triggering choice is picked."
        )
    )
    missing_context: str = dspy.OutputField(
        desc=(
            "What additional information would a human StS expert have that "
            "you lack for this decision? Be specific (e.g. 'exact deck list', "
            "'card pool for Scrap Ooze', 'which card Bonfire would upgrade'). "
            "Say 'none' if you have everything you need."
        )
    )
    choice_index: str = dspy.OutputField(desc="The 0-based index of the chosen option.")


# ---------------------------------------------------------------------------
# Card removal signature
# ---------------------------------------------------------------------------


class CardRemoveSignature(StandardContext):
    """You are a Slay the Spire strategy expert choosing a card to remove from your deck.

    Removing a card thins your deck, making it more likely to draw your best cards.
    Basic cards (Strike, Defend) are usually good removal targets.  Curse cards
    should almost always be removed.  Rare/powerful cards should almost never be removed.

    Use the ``try_remove_card`` tool to simulate how your deck performs without
    each candidate card against upcoming encounters.  Pick the card whose removal
    gives the best survival outcome.
    """

    card_id: str = dspy.OutputField(
        desc="The exact card_id string to remove from deck, or 'skip' to cancel."
    )


# ---------------------------------------------------------------------------
# Rest site signature
# ---------------------------------------------------------------------------


class RestPickSignature(StandardContext):
    """You are a Slay the Spire strategy expert deciding what to do at a Rest Site.

    You can either REST (heal 30% of max HP) or UPGRADE one card in your deck.

    Use the simulation tools to compare both options quantitatively:
      - simulate_upcoming: combat at your *current* HP (baseline reference).
      - try_rest: combat after healing 30% of max HP. Use this to measure how
        much the extra HP improves survivability before committing to REST.
      - try_upgrade <card_id>: combat with one card upgraded. Use this to measure
        the power spike from upgrading before committing to UPGRADE.

    Typical workflow: call simulate_upcoming once, then try_rest and/or
    try_upgrade for the options you are seriously considering, and compare
    the damage/survival numbers to pick the better option.

    Consider your current HP ratio, upcoming encounter difficulty, and which
    card upgrade gives the biggest power spike relative to the heal benefit.

    Card upgrade effects are shown in each card's 'upgrade' field.
    Simulation tools accept an optional encounter_id to target a specific
    enemy from the possible_encounters list.

    Output format: "REST" to heal, or "UPGRADE <card_id>" to upgrade a card.
    """

    upgradeable_cards: list[str] = dspy.InputField(
        desc="List of card IDs in deck that can still be upgraded (no + suffix)."
    )
    pick: str = dspy.OutputField(desc='"REST" or "UPGRADE <card_id>".')


# ---------------------------------------------------------------------------
# Shop signature
# ---------------------------------------------------------------------------


class ShopPickSignature(StandardContext):
    """You are a Slay the Spire strategy expert shopping at a merchant.

    Evaluate purchases using simulation tools:
      - try_shop_card: simulate adding a shop card to your deck.
      - try_shop_remove: simulate removing a deck card (costs removal gold).
      - try_shop_relic: simulate adding a shop relic.
      - try_shop_potion: estimate HP value of buying a potion.

    Also use simulate_upcoming and try_remove_card for baseline comparisons.

    Priorities:
    1. Survive upcoming elite/boss fights — buy cards/relics that improve probes.
    2. Thin the deck — remove Strikes/Defends when affordable and beneficial.
    3. Potions — buy when bag has space and upcoming fights are dangerous.
    4. Gold efficiency — don't overspend on marginal upgrades.

    Output a comma-separated action plan executed in order, then leave.
    Examples: "remove:Strike,buy_card:2" or "buy_relic:1,buy_potion:0,leave"
    Use exact action formats: remove:<card_id>, buy_card:<index>,
    buy_relic:<index>, buy_potion:<index>, leave.
    """

    shop_inventory: str = dspy.InputField(
        desc="Available shop slots with prices and card-removal cost."
    )
    actions: str = dspy.OutputField(
        desc='Comma-separated shop actions to take, ending with "leave" or empty.'
    )


# ---------------------------------------------------------------------------
# Strategy Agent
# ---------------------------------------------------------------------------

_REACT_V2_FAILURE_REASONS = frozenset(
    {
        "failed",
        "forced_submit",
        "parse_error",
        "context_window_exceeded",
        "empty_tool_calls",
        "max_iters",
    }
)


def _react_v2_failed(result: object) -> bool:
    return getattr(result, "termination_reason", None) in _REACT_V2_FAILURE_REASONS


class StrategyAgent(BaseStrategyAgent):
    """LLM-based card-pick agent with simulation tools and timeout.

    Inherits random-valid-option defaults from :class:`BaseStrategyAgent`
    for every decision except :meth:`pick_card`, which is overridden to
    consult an LLM via dspy.ReActV2.

    Parameters
    ----------
    timeout_seconds:
        Wall-clock budget per card pick decision (default 300 s = 5 min).
    model:
        LM model name (default ``"deepseek-v4-flash"``).
    seed:
        Forwarded to :class:`BaseStrategyAgent` for the inherited random
        decisions (Neow, route, rest, events, boss relic).  Shop visits use
        :meth:`shop` with LLM + shop simulation tools.
    max_simulations:
        MCTS simulation budget per tool call (default 100).
    max_nodes:
        MCTS node-expansion budget per tool call (default 1000).

    Usage
    -----
    ::

        agent = StrategyAgent(timeout_seconds=300)
        pick = agent.pick_card(character, ["Anger", "Inflame", "Feed"],
                               upcoming, seed=42)
    """

    def __init__(
        self,
        timeout_seconds: int = DEFAULT_TIMEOUT,
        model: str = DEFAULT_MODEL,
        seed: int | None = None,
        max_simulations: int = 100,
        max_nodes: int = 1000,
    ) -> None:
        super().__init__(seed=seed)
        self.timeout = timeout_seconds
        self.model = model
        self.max_simulations = max_simulations
        self.max_nodes = max_nodes
        self._start_time: float = 0.0
        self._timed_out: bool = False
        self._sim_log: list[str] = []

    # -- budget enforcement --------------------------------------------------

    def _check_budget(self) -> None:
        """Raise :class:`TimeoutError` if the decision budget is exhausted."""
        if self._timed_out:
            raise TimeoutError("Strategy budget already exceeded")
        elapsed = time.time() - self._start_time
        if elapsed > self.timeout:
            self._timed_out = True
            raise TimeoutError(
                f"Strategy budget of {self.timeout}s exceeded (elapsed: {elapsed:.1f}s)"
            )

    def _resolve_map_for_view(
        self,
        character: Character,
        sts_map: StSMap | None,
        current_position: tuple[int, int] | None,
    ) -> tuple[StSMap | None, tuple[int, int] | None]:
        effective_map = sts_map if sts_map is not None else self._sts_map
        effective_pos = current_position or self._current_map_position(character)
        return effective_map, effective_pos

    def _build_map_view(
        self,
        character: Character,
        sts_map: StSMap | None,
        current_position: tuple[int, int] | None,
    ) -> str:
        from .map_routing import MapViewError, build_scored_map_view

        effective_map, effective_pos = self._resolve_map_for_view(
            character,
            sts_map,
            current_position,
        )
        if effective_map is None:
            raise MapViewError("sts_map is required for scored map view")
        if effective_pos is None:
            raise MapViewError("current_position is required for scored map view")
        return build_scored_map_view(
            effective_map,
            character,
            effective_pos,
            committed_path=self._map_committed_path,
        )

    # -- main entry point ----------------------------------------------------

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
        """Pick a card from reward choices using LLM + simulation."""
        map_view = self._build_map_view(character, sts_map, current_position)
        return self._pick_card_traced(
            character,
            card_choices,
            seed,
            map_view,
        )

    @mlflow.trace(name="pick_card")
    def _pick_card_traced(
        self,
        character: Character,
        card_choices: list[str],
        seed: int,
        map_view: str,
    ) -> str | None:
        """Traced pick_card body — inputs exclude raw ``sts_map`` (see ``map_view``)."""
        ensure_lm()
        self._start_time = time.time()
        self._timed_out = False
        self._sim_log = []

        card_infos = [_card_info(c) for c in card_choices]
        encounters_view = _format_possible_encounters(self.get_possible_encounters())

        span = mlflow.get_current_active_span()
        if span:
            span.set_attributes(
                {
                    "character_state": character.summary(),
                    "card_choices": ", ".join(c.card_id for c in card_infos),
                    "seed": seed,
                    "map_view": map_view,
                }
            )

        # Create context-bound tools with configurable sim budget.
        # Tools catch TimeoutError and return a "budget exhausted" message
        # instead of propagating the exception, so the LLM gets one final
        # ReAct iteration to make a decision from collected results.
        tools = _make_tools(
            character,
            self._check_budget,
            max_simulations=self.max_simulations,
            max_nodes=self.max_nodes,
            sim_log=self._sim_log,
            possible_encounters=self.get_possible_encounters(),
        )

        try:
            react = dspy.ReActV2(CardPickSignature, tools=tools, max_iters=8)
            result = react(
                character_state=character.summary(),
                deck_cards=list(character.deck),
                card_choices=card_infos,
                map_view=map_view,
                possible_encounters=encounters_view,
            )
            raw_pick: str = getattr(result, "pick", "").strip()

            if raw_pick.lower() in ("skip", "none"):
                log.info("LLM strategy: skipped (%s)", card_choices)
                self._set_pick_attrs(None, fallback=False)
                return None

            if not raw_pick and _react_v2_failed(result):
                pick = self._forced_pick(card_infos)
                self._set_pick_attrs(pick, fallback=True)
                return pick

            if not raw_pick:
                log.info("LLM strategy: skipped (%s)", card_choices)
                self._set_pick_attrs(None, fallback=False)
                return None

            # Exact match (case-insensitive)
            for info in card_infos:
                if info.card_id.lower() == raw_pick.lower():
                    log.info("LLM strategy: picked %s", info.card_id)
                    self._set_pick_attrs(info.card_id, fallback=False)
                    return info.card_id

            # Substring match (LLM sometimes adds spaces/words)
            for info in card_infos:
                if (
                    raw_pick.lower() in info.card_id.lower()
                    or info.card_id.lower() in raw_pick.lower()
                ):
                    log.info(
                        "LLM strategy: fuzzy-matched '%s' → %s",
                        raw_pick,
                        info.card_id,
                    )
                    self._set_pick_attrs(info.card_id, fallback=False)
                    return info.card_id

            log.warning(
                "LLM returned '%s' not matching choices %s; forced pick",
                raw_pick,
                card_choices,
            )
            pick = self._forced_pick(card_infos)
            self._set_pick_attrs(pick, fallback=True)
            return pick

        except Exception as exc:
            elapsed = time.time() - self._start_time
            log.warning(
                "Strategy agent error after %.1fs (%d sims collected): %s; forced pick",
                elapsed,
                len(self._sim_log),
                exc,
            )
            pick = self._forced_pick(card_infos)
            self._set_pick_attrs(pick, fallback=True)
            return pick

    def _set_pick_attrs(self, pick: str | None, *, fallback: bool) -> None:
        """Set result attributes on the active MLflow span."""
        span = mlflow.get_current_active_span()
        if span is None:
            return
        elapsed = time.time() - self._start_time
        span.set_attributes(
            {
                "pick": pick or "skip",
                "fallback": fallback,
                "elapsed_seconds": round(elapsed, 2),
                "timed_out": self._timed_out,
                "sim_count": len(self._sim_log),
            }
        )

    # -- deterministic fallback ----------------------------------------------

    @staticmethod
    def _forced_pick(card_choices: list[CardInfo]) -> str | None:
        """Deterministic fallback when the LLM fails or times out.

        Priority: rare → uncommon → first card.
        """
        for info in card_choices:
            if info.rarity == "rare":
                return info.card_id
        for info in card_choices:
            if info.rarity == "uncommon":
                return info.card_id
        return card_choices[0].card_id if card_choices else None

    # -- event entry point ----------------------------------------------------

    def pick_event_choice(
        self,
        event: "EventSpec",
        character: Character,
        *,
        extra_context: str = "",
        reset_budget: bool = True,
        **kwargs: object,
    ) -> int:
        """Choose an event branch using the LLM.

        Returns the 0-based index into ``event.choices``.
        Falls back to the first choice on error.

        Parameters
        ----------
        extra_context:
            Optional open-knowledge string appended to the event description
            (e.g. Match and Keep pool composition or current grid state).
        reset_budget:
            When ``False``, the existing ``_start_time`` / ``_timed_out``
            state is preserved so that a sequence of calls (e.g. the 10
            slot-picks inside a single Match and Keep event) share one
            budget window.
        """
        if reset_budget:
            self._start_time = time.time()
            self._timed_out = False
        self._sim_log = []

        if not event.choices:
            return 0

        sts_map = kwargs.get("sts_map")
        current_position = kwargs.get("current_position")
        map_view = self._build_map_view(character, sts_map, current_position)
        encounters_view = _format_possible_encounters(self.get_possible_encounters())
        choice_labels = [f"[{i}] {ch.label}" for i, ch in enumerate(event.choices)]
        choice_names = [ch.label for ch in event.choices]
        event_description = f"Event: {event.event_id}\n{event.description}"
        if extra_context:
            event_description += f"\n\nContext: {extra_context}"
        event_encounters = list(getattr(event, "possible_encounters", ()) or ())

        return self._pick_event_choice_traced(
            character,
            event.event_id,
            event_description,
            choice_labels,
            choice_names,
            event_encounters,
            map_view,
            encounters_view,
        )

    @mlflow.trace(name="pick_event_choice")
    def _pick_event_choice_traced(
        self,
        character: Character,
        event_id: str,
        event_description: str,
        choice_labels: list[str],
        choice_names: list[str],
        event_encounters: list[str],
        map_view: str,
        encounters_view: str,
    ) -> int:
        """Traced event pick — inputs exclude raw ``EventSpec`` / ``sts_map``."""
        ensure_lm()

        tools = _make_tools(
            character,
            self._check_budget,
            max_simulations=self.max_simulations,
            max_nodes=self.max_nodes,
            sim_log=self._sim_log,
            possible_encounters=self.get_possible_encounters(),
        )

        try:
            react = dspy.ReActV2(EventPickSignature, tools=tools, max_iters=8)
            result = react(
                character_state=character.summary(),
                deck_cards=list(character.deck),
                event_description=event_description,
                event_choices=choice_labels,
                event_encounters=event_encounters,
                map_view=map_view,
                possible_encounters=encounters_view,
            )

            raw_choice = getattr(result, "choice_index", "0").strip()
            reasoning = getattr(result, "reasoning", "")
            missing = getattr(result, "missing_context", "")

            try:
                idx = int(raw_choice)
            except ValueError:
                import re

                m = re.search(r"\d+", raw_choice)
                idx = int(m.group()) if m else 0

            idx = max(0, min(idx, len(choice_names) - 1))
            choice_label = choice_names[idx]

            log.info(
                "LLM event %s: choice=%d (%s) | reasoning=%s | missing=%s",
                event_id,
                idx,
                choice_label,
                reasoning[:120],
                missing[:120],
            )

            span = mlflow.get_current_active_span()
            if span:
                span.set_attributes(
                    {
                        "event_id": event_id,
                        "choice_idx": idx,
                        "choice_label": choice_label,
                        "reasoning": reasoning[:500],
                        "missing_context": missing[:500],
                        "num_choices": len(choice_names),
                        "map_view": map_view,
                    }
                )

            return idx

        except Exception:
            log.exception(
                "LLM event %s: error, falling back to choice 0",
                event_id,
            )
            return 0

    # -- rest site entry point ------------------------------------------------

    def pick_rest_choice(
        self,
        character: Character,
        **kwargs: object,
    ) -> RestResult:
        """Decide REST vs UPGRADE at a rest site using LLM + simulation.

        Uses ``self.get_possible_encounters()`` to get fresh encounter info.
        """
        self._start_time = time.time()
        self._timed_out = False
        self._sim_log = []

        from sts_env.combat.cards import get_spec

        upgradeable = sorted(
            {c for c in character.deck if not c.endswith("+") and get_spec(c).upgrade}
        )

        sts_map = kwargs.get("sts_map")
        current_position = kwargs.get("current_position")
        map_view = self._build_map_view(character, sts_map, current_position)
        encounters_view = _format_possible_encounters(self.get_possible_encounters())

        return self._pick_rest_choice_traced(
            character,
            upgradeable,
            map_view,
            encounters_view,
        )

    @mlflow.trace(name="pick_rest_choice")
    def _pick_rest_choice_traced(
        self,
        character: Character,
        upgradeable: list[str],
        map_view: str,
        encounters_view: str,
    ) -> RestResult:
        """Traced rest pick — inputs exclude raw ``sts_map``."""
        ensure_lm()

        tools = _make_tools(
            character,
            self._check_budget,
            max_simulations=self.max_simulations,
            max_nodes=self.max_nodes,
            sim_log=self._sim_log,
            possible_encounters=self.get_possible_encounters(),
        )

        try:
            react = dspy.ReActV2(RestPickSignature, tools=tools, max_iters=8)
            result = react(
                character_state=character.summary(),
                deck_cards=list(character.deck),
                upgradeable_cards=upgradeable,
                map_view=map_view,
                possible_encounters=encounters_view,
            )
            raw_pick: str = getattr(result, "pick", "").strip()

            if raw_pick.upper().startswith("UPGRADE"):
                parts = raw_pick.split(None, 1)
                if len(parts) == 2:
                    card_id = parts[1].strip()
                    if card_id in upgradeable:
                        log.info("LLM strategy rest: upgrade %s", card_id)
                        return RestResult(
                            choice=RestChoice.UPGRADE,
                            card_upgraded=card_id,
                        )
                log.warning(
                    "LLM strategy rest: invalid upgrade target %r, healing", raw_pick
                )

            log.info("LLM strategy rest: healing")
            return RestResult(choice=RestChoice.REST)

        except Exception:
            log.exception("LLM strategy rest: error, falling back to heal")
            return RestResult(choice=RestChoice.REST)

    # -- card removal entry point -----------------------------------------------

    def pick_card_to_remove(
        self,
        character: Character,
        **kwargs: object,
    ) -> str | None:
        """Choose a card to remove from the deck.

        Uses ``try_remove_card`` simulation tool to evaluate the impact of
        removing each candidate.  Returns the card_id to remove, or None.
        """
        self._start_time = time.time()
        self._timed_out = False
        self._sim_log = []

        sts_map = kwargs.get("sts_map")
        current_position = kwargs.get("current_position")
        map_view = self._build_map_view(character, sts_map, current_position)
        encounters_view = _format_possible_encounters(self.get_possible_encounters())

        return self._pick_card_to_remove_traced(
            character,
            map_view,
            encounters_view,
        )

    @mlflow.trace(name="pick_card_to_remove")
    def _pick_card_to_remove_traced(
        self,
        character: Character,
        map_view: str,
        encounters_view: str,
    ) -> str | None:
        """Traced card removal — inputs exclude raw ``sts_map``."""
        ensure_lm()

        tools = _make_tools(
            character,
            self._check_budget,
            max_simulations=self.max_simulations,
            max_nodes=self.max_nodes,
            sim_log=self._sim_log,
            possible_encounters=self.get_possible_encounters(),
        )

        try:
            react = dspy.ReActV2(CardRemoveSignature, tools=tools, max_iters=8)
            result = react(
                character_state=character.summary(),
                deck_cards=list(character.deck),
                map_view=map_view,
                possible_encounters=encounters_view,
            )
            raw_pick: str = getattr(result, "card_id", "").strip()

            if raw_pick and raw_pick in character.deck:
                log.info("LLM card removal: removing %s", raw_pick)
                return raw_pick

            log.warning("LLM card removal: invalid pick %r, skipping", raw_pick)
            return None

        except Exception:
            log.exception("LLM card removal: error, skipping removal")
            return None

    # -- shop entry point -----------------------------------------------------

    def shop(
        self,
        inventory: "ShopInventory",
        character: Character,
    ) -> None:
        """Decide shop purchases using LLM + simulation tools."""
        self._start_time = time.time()
        self._timed_out = False
        self._sim_log = []

        map_view = self._build_map_view(
            character,
            self._sts_map,
            self._current_map_position(character),
        )
        encounters_view = _format_possible_encounters(
            self.get_possible_encounters(),
        )
        shop_inventory = format_shop_inventory(inventory)

        try:
            actions = self._shop_traced(
                character,
                shop_inventory,
                map_view,
                encounters_view,
            )
            for action in actions:
                if not execute_shop_action(action, inventory, character):
                    log.warning("LLM shop: action failed or skipped: %s", action)
        except Exception:
            log.exception("LLM shop: error, falling back to heuristic")
            super().shop(inventory, character)

    @mlflow.trace(name="shop")
    def _shop_traced(
        self,
        character: Character,
        shop_inventory: str,
        map_view: str,
        encounters_view: str,
    ) -> list[str]:
        """Traced shop plan — inputs exclude raw ``ShopInventory`` / ``sts_map``."""
        ensure_lm()

        tools = _make_shop_tools(
            character,
            self._check_budget,
            max_simulations=self.max_simulations,
            max_nodes=self.max_nodes,
            sim_log=self._sim_log,
            possible_encounters=self.get_possible_encounters(),
        )

        react = dspy.ReActV2(ShopPickSignature, tools=tools, max_iters=8)
        result = react(
            character_state=character.summary(),
            deck_cards=list(character.deck),
            map_view=map_view,
            possible_encounters=encounters_view,
            shop_inventory=shop_inventory,
        )
        raw_actions = getattr(result, "actions", "leave").strip()
        actions = parse_shop_actions(raw_actions)
        log.info("LLM shop: plan=%r parsed=%s", raw_actions, actions)
        return actions