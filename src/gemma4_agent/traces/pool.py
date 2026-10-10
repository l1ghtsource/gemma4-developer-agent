from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from gemma4_agent.traces.isolation import run_isolated
from gemma4_agent.traces.jobs import Job, read_status, write_status


def pending(jobs: list[Job], *, retry_errors: bool = False) -> list[Job]:
    selected: list[Job] = []
    for job in jobs:
        status = read_status(job.directory)
        if status is None or (retry_errors and str(status.get("status", "")).endswith("_error")):
            selected.append(job)
    return selected


def _failure(job: Any, error: BaseException) -> dict[str, Any]:
    if isinstance(job, Job):
        record = {
            "job": [job.kind, job.task_id, job.sample],
            "status": f"{job.kind}_error",
            "error": f"worker_failed: {error!r}",
        }
        return write_status(job.directory, record)
    return {"job": repr(job), "status": "infrastructure_error", "error": repr(error)}


def run_pool(jobs: list[Any], worker: Callable[[Any], Any], *, max_workers: int) -> list[Any]:
    """Run each job in its own spawned process so patches and crashes never leak between jobs."""
    results: list[Any] = []
    with ThreadPoolExecutor(max_workers=max_workers) as threads:
        futures = {threads.submit(run_isolated, worker, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as error:
                results.append(_failure(futures[future], error))
    return results
