"""Lazy LLM exports — SimStrategyAgent must not require dspy at import time."""

from __future__ import annotations

import sys

import pytest


def test_sim_strategy_agent_import_without_eager_llm_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing SimStrategyAgent must not load llm_agent (and thus dspy)."""
    # monkeypatch restores the module afterwards: a bare pop left later tests
    # importing a second llm_agent module, so patches on
    # ``sts_agent.strategy.llm_agent.*`` missed the objects under test.
    monkeypatch.delitem(sys.modules, "sts_agent.strategy.llm_agent", raising=False)
    from sts_agent.strategy import sim_agent as sim_mod

    assert "sts_agent.strategy.llm_agent" not in sys.modules
    from sts_agent.strategy import SimStrategyAgent

    assert SimStrategyAgent is sim_mod.SimStrategyAgent
    assert "sts_agent.strategy.llm_agent" not in sys.modules


def test_strategy_agent_lazy_export() -> None:
    """StrategyAgent is available via PEP 562 lazy export."""
    from sts_agent.strategy import StrategyAgent
    from sts_agent.strategy.llm_agent import StrategyAgent as DirectStrategyAgent

    assert StrategyAgent is DirectStrategyAgent
