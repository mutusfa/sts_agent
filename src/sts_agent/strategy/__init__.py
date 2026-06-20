"""Strategy layer — simulation tools and agents for run-level decisions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import BaseStrategyAgent
from .sim_agent import SimStrategyAgent
from .simulate import (
    SimDistribution,
    probe_after_rest,
    probe_encounter,
    probe_with_card,
    probe_with_relic,
    probe_with_upgrade,
    probe_without_card,
)

if TYPE_CHECKING:
    from .llm_agent import StrategyAgent, configure_lm, ensure_lm

__all__ = [
    "BaseStrategyAgent",
    "SimStrategyAgent",
    "StrategyAgent",
    "SimDistribution",
    "configure_lm",
    "ensure_lm",
    "probe_after_rest",
    "probe_encounter",
    "probe_with_card",
    "probe_with_relic",
    "probe_with_upgrade",
    "probe_without_card",
]

_LLM_EXPORTS = frozenset({"StrategyAgent", "configure_lm", "ensure_lm"})


def __getattr__(name: str):
    if name in _LLM_EXPORTS:
        from . import llm_agent

        return getattr(llm_agent, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
