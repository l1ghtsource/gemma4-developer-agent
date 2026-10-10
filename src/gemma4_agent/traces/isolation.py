import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any


def run_isolated(function: Callable[..., Any], /, *args: Any) -> Any:
    """Run one call in a fresh spawned process: harness patches are process-global."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as process:
        return process.submit(function, *args).result()
