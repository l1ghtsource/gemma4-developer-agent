import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

from gemma4_agent.traces.jobs import Job, read_status


def pending(jobs: list[Job], *, retry_errors: bool = False) -> list[Job]:
    selected: list[Job] = []
    for job in jobs:
        status = read_status(job.directory)
        if status is None or (retry_errors and str(status.get("status", "")).endswith("_error")):
            selected.append(job)
    return selected


def run_pool(jobs: list[Any], worker: Callable[[Any], Any], *, max_workers: int) -> list[Any]:
    """Run each job in a fresh spawned process so harness patches never leak between jobs."""
    context = multiprocessing.get_context("spawn")
    results: list[Any] = []
    with ProcessPoolExecutor(
        max_workers=max_workers, mp_context=context, max_tasks_per_child=1
    ) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                results.append({"status": "infrastructure_error", "error": repr(error)})
    return results
