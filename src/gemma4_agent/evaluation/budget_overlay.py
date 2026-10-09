import ast
import hashlib
import importlib.metadata
import inspect
from typing import Any

RUNNER_SHA256 = "dff7d2505340633c3fe50ba7073f2609fb2b41becd69c356d9af25cc4c1f98dd"
REVIEWED_RUNNERS = {
    "0.2.7": RUNNER_SHA256,
    "0.2.11": "4d7eccabd203c26f7c39e882684d2fd851f383f6a5c76c4a75b0e559cd5d6a18",
}
REPLACEMENTS = {
    "config.budget.turns if config.budget.turns is not None else 500": "config.budget.turns if config.budget.turns is not None else float('inf')",
    "RunConfig(max_llm_calls=remaining_turns)": "RunConfig(max_llm_calls=remaining_turns if config.budget.turns is not None else 0)",
}


def unlimited_turns_source(source: str) -> str:
    """Make null turns unbounded in the pinned runner, preserving explicit budgets."""
    for original, replacement in REPLACEMENTS.items():
        if source.count(original) != 1:
            raise ValueError("Unexpected SDK turn-budget implementation: " + original)
        source = source.replace(original, replacement)
    return source


def overlay_metadata() -> dict[str, Any]:
    from swegemma.harness import agent_runner  # ty: ignore[unresolved-import]

    source = inspect.getsource(agent_runner)
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != REVIEWED_RUNNERS.get(importlib.metadata.version("swegemma")):
        raise ValueError("Unreviewed SDK runner; cannot remove the hidden 500-call fallback")
    return {
        "policy": "null_turns_unbounded_v1",
        "original_runner_sha256": digest,
        "execution_overlay_sha256": hashlib.sha256(
            unlimited_turns_source(source).encode()
        ).hexdigest(),
        "adk_run_config_max_llm_calls": 0,
        "limitation": "Local evaluation budget override. Private Kaggle entrypoint budget handling is unverified; scorer and sandbox backend unchanged.",
    }


def install_unlimited_turns() -> dict[str, Any]:
    """Apply only a budget override in memory, leaving installed SDK files intact."""
    from swegemma.harness import agent_runner  # ty: ignore[unresolved-import]

    record = overlay_metadata()
    tree = ast.parse(unlimited_turns_source(inspect.getsource(agent_runner)))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "run_agent_sandbox"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = dict(vars(agent_runner))
    exec(compile(module, agent_runner.__file__, "exec"), namespace)
    # Preserve aliases already imported by the evaluator and harness.
    agent_runner.run_agent_sandbox.__code__ = namespace["run_agent_sandbox"].__code__
    return record
