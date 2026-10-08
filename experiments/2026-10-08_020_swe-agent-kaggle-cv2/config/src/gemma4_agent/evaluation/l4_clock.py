import time
from dataclasses import dataclass, field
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


def install_pacing(clock: L4Clock) -> None:
    """Replace only measured model latency in this isolated worker's task clock."""
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]

    generate = LiteLlm.generate_content_async
    original_elapsed = SwegemmaContext.agent_elapsed_seconds.fget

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
        for response in responses:
            yield response

    LiteLlm.generate_content_async = paced
    SwegemmaContext.agent_elapsed_seconds = property(elapsed)
