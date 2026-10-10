import os

import pytest

from gemma4_agent.traces.isolation import run_isolated
from tests.traces import pool_workers
from tests.traces.pool_workers import bump_counter, child_pid, raise_value_error


def test_run_isolated_gives_every_call_fresh_module_state() -> None:
    assert run_isolated(bump_counter) == 1
    assert run_isolated(bump_counter) == 1
    assert pool_workers.COUNTER == 0


def test_run_isolated_runs_in_a_child_process() -> None:
    assert run_isolated(child_pid, 0) != os.getpid()


def test_run_isolated_reraises_the_child_exception() -> None:
    with pytest.raises(ValueError, match="boom"):
        run_isolated(raise_value_error, "boom")
