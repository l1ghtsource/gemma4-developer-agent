import asyncio
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.evaluation.l4_clock import L4Clock, install_pacing


def test_virtual_clock_replaces_model_time_and_resets_uncached_prompt_after_compaction() -> None:
    clock = L4Clock()
    first = clock.record(1000, 100, 2.0)
    second = clock.record(1200, 50, 1.0)
    third = clock.record(600, 20, 0.5)
    assert [c["new_prompt_tokens"] for c in clock.calls] == [1000, 200, 600]
    assert first == pytest.approx(3.635)
    assert clock.elapsed(10.0) == pytest.approx(6.5 + first + second + third)


def test_output_thinking_is_charged_once_in_total_completion_tokens() -> None:
    clock = L4Clock()
    assert clock.record(0, 8192, 0) == pytest.approx(236.7488)


@pytest.mark.parametrize(("prompt", "output", "wall"), [(-1, 1, 1), (1, -1, 1), (1, 1, -1)])
def test_negative_measurements_are_rejected(prompt: int, output: int, wall: float) -> None:
    with pytest.raises(ValueError, match="Negative"):
        L4Clock().record(prompt, output, wall)


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(now=0.0, output=100, actual=20.0)

    class Context:
        agent_start_time: float | None = None
        budget = SimpleNamespace(time_minutes=4.5)

        def start_agent_session(self) -> None:
            self.agent_start_time = state.now

        @property
        def agent_elapsed_seconds(self) -> float:
            return state.now - (self.agent_start_time or 0)

    class Model:
        async def generate_content_async(self, request: Any, stream: bool = False) -> Any:
            state.now += state.actual
            yield SimpleNamespace(
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1000, candidates_token_count=state.output
                )
            )

    class EvalCoreError(Exception):
        pass

    runner = SimpleNamespace(asyncio=asyncio)
    sandbox_base = ModuleType("adk_eval_core.sandbox.base")
    sandbox_base.__dict__["time"] = SimpleNamespace(perf_counter=lambda: state.now)
    modules = {
        "google.adk.models.lite_llm": {"LiteLlm": Model},
        "swegemma.context": {"SwegemmaContext": Context},
        "swegemma.harness": {"agent_runner": runner},
        "adk_eval_core.errors": {"EvalCoreError": EvalCoreError},
        "adk_eval_core.sandbox": {"base": sandbox_base},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("gemma4_agent.evaluation.l4_clock.time.monotonic", lambda: state.now)
    monkeypatch.setattr("gemma4_agent.evaluation.l4_clock.time.perf_counter", lambda: state.now)
    return SimpleNamespace(
        state=state,
        context=Context(),
        model=Model(),
        runner=runner,
        error=EvalCoreError,
        sandbox_base=sandbox_base,
    )


def test_slow_h200_call_is_charged_as_virtual_l4_without_premature_timeout(
    runtime: SimpleNamespace,
) -> None:
    runtime.state.actual = 400
    clock = L4Clock()
    install_pacing(clock)
    runtime.context.start_agent_session()

    async def call() -> list:
        return [r async for r in runtime.model.generate_content_async(None)]

    assert len(asyncio.run(call())) == 1
    assert runtime.context.agent_elapsed_seconds == pytest.approx(3.635)
    assert clock.complete


def test_virtual_deadline_discards_response_and_cannot_be_retried_by_model_plugin(
    runtime: SimpleNamespace,
) -> None:
    runtime.state.output = 10000
    clock = L4Clock()
    install_pacing(clock)
    runtime.context.start_agent_session()

    async def call() -> list:
        return [r async for r in runtime.model.generate_content_async(None)]

    with pytest.raises(TimeoutError, match="L4-paced") as caught:
        asyncio.run(call())
    assert isinstance(caught.value, runtime.error)
    assert clock.complete
    assert len(clock.calls) == 1


def test_h200_hang_guard_matches_andrey_and_null_budget_stays_unbounded(
    runtime: SimpleNamespace,
) -> None:
    install_pacing(L4Clock())

    async def check() -> None:
        now = asyncio.get_running_loop().time()
        assert runtime.runner.asyncio.timeout(10).when() == pytest.approx(now + 30, abs=0.1)
        assert runtime.runner.asyncio.timeout(None).when() is None

    asyncio.run(check())


def test_skill_clock_substitutes_batched_model_latency_but_retains_setup_and_commands(
    runtime: SimpleNamespace,
) -> None:
    runtime.state.now = 17
    runtime.state.actual = 400
    stock_time = runtime.sandbox_base.time
    clock = L4Clock()
    install_pacing(clock, pace_skill_deadline=True)
    runtime.context.start_agent_session()

    async def call() -> None:
        _ = [r async for r in runtime.model.generate_content_async(None)]

    asyncio.run(call())
    assert runtime.sandbox_base.time.perf_counter() == pytest.approx(17 + 3.635)
    assert runtime.context.agent_elapsed_seconds == pytest.approx(3.635)
    assert stock_time.perf_counter() == 417
    runtime.state.now += 30
    assert runtime.sandbox_base.time.perf_counter() == pytest.approx(17 + 3.635 + 30)
    # Preparation can exhaust the stock setup-inclusive executor before the agent.
    runtime.state.now += 225
    assert runtime.sandbox_base.time.perf_counter() > 270
    assert runtime.context.agent_elapsed_seconds < 270


def test_legacy_protocol_retains_stock_skill_clock(runtime: SimpleNamespace) -> None:
    stock_time = runtime.sandbox_base.time
    install_pacing(L4Clock())
    assert runtime.sandbox_base.time is stock_time
