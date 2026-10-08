from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.evaluation.budget_overlay import unlimited_turns_source

SOURCE = """
def run(config, used):
    max_llm_calls = config.budget.turns if config.budget.turns is not None else 500
    remaining_turns = max_llm_calls - used
    if remaining_turns <= 0:
        return 'exhausted'
    return RunConfig(max_llm_calls=remaining_turns)
"""


@pytest.mark.parametrize("used", [0, 500, 501, 1000000])
def test_null_turns_pass_the_old_500_call_boundary(used: int) -> None:
    namespace: dict[str, Any] = {"RunConfig": lambda **kwargs: kwargs}
    exec(unlimited_turns_source(SOURCE), namespace)
    config = SimpleNamespace(budget=SimpleNamespace(turns=None))
    assert namespace["run"](config, used) == {"max_llm_calls": 0}


def test_explicit_turn_budget_retains_its_remaining_call_limit() -> None:
    namespace: dict[str, Any] = {"RunConfig": lambda **kwargs: kwargs}
    exec(unlimited_turns_source(SOURCE), namespace)
    config = SimpleNamespace(budget=SimpleNamespace(turns=10))
    assert namespace["run"](config, 7) == {"max_llm_calls": 3}
    assert namespace["run"](config, 10) == "exhausted"


@pytest.mark.parametrize("source", [SOURCE.replace("else 500", "else 1000"), SOURCE + SOURCE])
def test_changed_sdk_implementation_requires_review(source: str) -> None:
    with pytest.raises(ValueError, match="Unexpected SDK"):
        unlimited_turns_source(source)
