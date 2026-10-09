import asyncio
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any


@dataclass
class L4Clock:
    previous_prompt: int = 0
    model_wall_s: float = 0.0
    model_l4_s: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)
    complete: bool = True

    def record(self, prompt: int, output: int, actual_s: float) -> float:
        """Use Andrey's sequential TP4 L4 fit, including output thinking tokens."""
        if min(prompt, output, actual_s) < 0:
            raise ValueError("Negative token/time measurement")
        new = prompt - self.previous_prompt if prompt >= self.previous_prompt else prompt
        target = 0.0289 * output + 0.00069 * new + 0.000055 * prompt
        self.previous_prompt = prompt
        self.model_wall_s += actual_s
        self.model_l4_s += target
        self.calls.append(
            {
                "prompt_tokens": prompt,
                "new_prompt_tokens": new,
                "output_tokens": output,
                "h200_wall_s": actual_s,
                "l4_s": target,
            }
        )
        return target

    def elapsed(self, wall_s: float) -> float:
        return max(0.0, wall_s - self.model_wall_s + self.model_l4_s)


def install_pacing(clock: L4Clock, *, pace_skill_deadline: bool = False) -> None:
    """Replace only measured model latency in this isolated worker's task clock."""
    from adk_eval_core.errors import EvalCoreError  # ty: ignore[unresolved-import]
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.harness import agent_runner  # ty: ignore[unresolved-import]

    class PacedTimeout(EvalCoreError, TimeoutError):
        """End the virtual session without ModelRetryPlugin retrying its timeout."""

    generate = LiteLlm.generate_content_async
    original_elapsed = SwegemmaContext.agent_elapsed_seconds.fget
    original_start = SwegemmaContext.start_agent_session
    context: Any = None

    def start_session(current: Any) -> None:
        nonlocal context
        context = current
        original_start(current)

    def elapsed(context: Any) -> float:
        actual = original_elapsed(context)
        return clock.elapsed(actual) if context.agent_start_time is not None else actual

    async def paced(model: Any, request: Any, stream: bool = False) -> Any:
        started = time.monotonic()
        try:
            responses = [response async for response in generate(model, request, stream=stream)]
        except BaseException:
            clock.model_wall_s += time.monotonic() - started
            clock.complete = False
            raise
        actual = time.monotonic() - started
        usage = next((r.usage_metadata for r in reversed(responses) if r.usage_metadata), None)
        if usage is None:
            clock.complete = False
        else:
            # LiteLlm maps provider completion_tokens (reasoning included) to candidates_token_count.
            clock.record(usage.prompt_token_count or 0, usage.candidates_token_count or 0, actual)
            if (
                context is not None
                and context.budget.time_minutes is not None
                and elapsed(context) > context.budget.time_minutes * 60
            ):
                raise PacedTimeout("L4-paced session time limit")
        for response in responses:
            yield response

    LiteLlm.generate_content_async = paced
    SwegemmaContext.agent_elapsed_seconds = property(elapsed)
    SwegemmaContext.start_agent_session = start_session
    # Match Andrey: virtual budget checks govern the session; retain a 3x H200 hang guard.
    agent_runner.asyncio = SimpleNamespace(**vars(asyncio))
    agent_runner.asyncio.timeout = lambda s: asyncio.timeout(None if s is None else 3 * s)
    if pace_skill_deadline:
        from adk_eval_core.sandbox import base  # ty: ignore[unresolved-import]

        # Preserve the executor's setup-inclusive origin and command cap. Only its
        # module's clock substitutes model latency, just like the agent clock.
        base.time = SimpleNamespace(**vars(time))
        base.time.perf_counter = lambda: time.perf_counter() - clock.model_wall_s + clock.model_l4_s
