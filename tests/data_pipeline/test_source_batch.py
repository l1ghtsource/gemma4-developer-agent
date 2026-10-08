import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline.github import GitHub, GitHubUnavailable
from gemma4_agent.data_pipeline.source_batch import SourceBatcher, repository_fragment


class BatchAPI(GitHub):
    def __init__(self, root: Path, *, fail_batch: bool = False) -> None:
        super().__init__(root)
        self.calls = 0
        self.lock = threading.Lock()
        self.fail_batch = fail_batch

    def query(self, args: list[str]) -> Any:
        with self.lock:
            self.calls += 1
        query = args[-1]
        aliases = re.findall(r"(t\d+): repository", query)
        if aliases:
            if self.fail_batch:
                raise GitHubUnavailable("one reference unavailable", kind="not_found")
            return {"data": {alias: {"identity": alias} for alias in aliases}}
        if 'name:"bad"' in query:
            raise GitHubUnavailable("missing", kind="not_found")
        return {"data": {"repository": {"identity": "good"}}}


def test_sources_batch_concurrent_requests_and_complete_every_future(tmp_path: Path) -> None:
    api = BatchAPI(tmp_path)
    batcher = SourceBatcher(api)
    barrier = threading.Barrier(32)

    def fetch(number: int) -> dict[str, Any] | None:
        barrier.wait(timeout=5)
        return batcher.fetch(repository_fragment("owner/repo", number))

    try:
        with ThreadPoolExecutor(max_workers=32) as pool:
            results = list(pool.map(fetch, range(32)))
        assert len(results) == 32
        assert all(result and "identity" in result for result in results)
        assert api.calls < 32
    finally:
        batcher.close()


def test_batch_failure_isolates_unavailable_reference(tmp_path: Path) -> None:
    api = BatchAPI(tmp_path, fail_batch=True)
    batcher = SourceBatcher(api)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            good = pool.submit(batcher.fetch, repository_fragment("owner/good", 1))
            bad = pool.submit(batcher.fetch, repository_fragment("owner/bad", 1))
            assert good.result(timeout=5) == {"identity": "good"}
            with pytest.raises(GitHubUnavailable):
                bad.result(timeout=5)
    finally:
        batcher.close()


@pytest.mark.parametrize("kind", ["transient", "rate_limit", "auth", "unknown"])
def test_shared_failure_does_not_fan_out_requests(tmp_path: Path, kind: str) -> None:
    class FailedAPI(GitHub):
        def __init__(self) -> None:
            super().__init__(tmp_path)
            self.calls = 0

        def query(self, args: list[str]) -> Any:
            self.calls += 1
            raise GitHubUnavailable("shared failure", kind=kind)

    api = FailedAPI()
    batcher = SourceBatcher(api)
    try:
        # A single consumer makes grouping deterministic for this regression.
        for _ in batcher.threads:
            batcher.jobs.put(None)
        for thread in batcher.threads:
            thread.join()
        from concurrent.futures import Future

        futures: list[Future[Any]] = [Future() for _ in range(8)]
        for number, future in enumerate(futures):
            batcher.jobs.put((repository_fragment("owner/repo", number), future))
        batcher.jobs.put(None)
        batcher.run()
        assert api.calls == 1
        for future in futures:
            with pytest.raises(GitHubUnavailable) as error:
                future.result()
            assert error.value.kind == kind
    finally:
        batcher.close()
