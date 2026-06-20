"""Tests for GremlinNob Enrage mechanics.

Real mechanic: Nob gains strength when the player plays a Skill card,
NOT when the player plays an Attack.
"""

import pytest
from sts_env.combat.encounters import gremlin_nob
from sts_env.combat import Action
from sts_env.combat.player_state import PlayerState
from sts_env.combat.state import ActionType


@pytest.fixture()
def nob_combat():
    return gremlin_nob(0, PlayerState.ironclad_starter())


def _get_nob(combat):
    obs = combat.observe()
    return obs.enemies[0]


def _nob_strength(combat):
    return _get_nob(combat).powers.get("strength", 0)


def _hand_card(combat, card_id):
    """Return the first Action for playing card_id from hand, or None."""
    obs = combat.observe()
    for action in combat.valid_actions():
        if action.action_type == ActionType.PLAY_CARD:
            card = obs.hand[action.hand_index]
            cid = card["card_id"] if isinstance(card, dict) else card.card_id
            if cid == card_id:
                return action
    return None


def test_attack_does_not_trigger_enrage(nob_combat):
    """Playing a Strike (Attack) must NOT increase GremlinNob's strength."""
    str_before = _nob_strength(nob_combat)

    strike = _hand_card(nob_combat, "Strike")
    assert strike is not None, "Strike not in starting hand"

    nob_combat.step(strike)
    str_after = _nob_strength(nob_combat)

    assert str_after == str_before, (
        f"GremlinNob strength went from {str_before} to {str_after} after playing Strike; "
        "Enrage should only fire on Skill cards"
    )


def test_skill_triggers_enrage(nob_combat):
    """Playing a Defend (Skill) MUST increase GremlinNob's strength by 2."""
    str_before = _nob_strength(nob_combat)

    defend = _hand_card(nob_combat, "Defend")
    assert defend is not None, "Defend not in starting hand"

    nob_combat.step(defend)
    str_after = _nob_strength(nob_combat)

    assert str_after == str_before + 2, (
        f"GremlinNob strength went from {str_before} to {str_after} after playing Defend; "
        "expected +2 from Enrage"
    )
