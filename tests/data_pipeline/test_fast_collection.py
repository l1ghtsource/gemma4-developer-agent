import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.data_pipeline import fast_collection as miner
from gemma4_agent.data_pipeline.github import GitHubUnavailable
from gemma4_agent.data_pipeline.models import PipelineConfig, Pool, Repository, write_json
from gemma4_agent.data_pipeline.snapshot import git
from gemma4_agent.data_pipeline.transport import PooledGitHub


@pytest.fixture(autouse=True)
def available_test_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(miner.shutil, "disk_usage", lambda root: SimpleNamespace(free=10 * 1024**3))


def inventory(root: Path) -> PipelineConfig:
    pools: list[Pool] = ["external_dev", "external_dev", "external_blind"]
    config = PipelineConfig(
        blocked_owners=[],
        repositories=[
            Repository(repo=f"owner{i}/repo", family=f"owner{i}", pool=pool, domain="test")
            for i, pool in enumerate(pools)
        ],
    )
    for repo in config.repositories:
        write_json(
            root / "pr-index" / (repo.repo.replace("/", "__") + ".json"),
            {"repo": repo.repo, "pool": repo.pool, "rows": [{"number": 1}, {"number": 2}]},
        )
    return config


def test_durable_queue_recovers_claim_and_never_reads_heldout(tmp_path: Path) -> None:
    config = inventory(tmp_path)
    heldout = tmp_path / "pr-index/owner2__repo.json"
    heldout.write_text("DO NOT READ")
    queue = miner.WorkQueue(tmp_path)
    queue.seed(config, 3)
    first = queue.claim(set())
    assert first is not None
    other = queue.claim({"owner0/repo"})
    assert other is not None
    assert other[1] == "owner1/repo"
    queue.close()
    queue = miner.WorkQueue(tmp_path)
    assert queue.counts() == {"pending": 3}
    recovered = queue.claim(set())
    assert recovered is not None
    assert recovered[0] not in {first[0], other[0]}
    resumed_ids = {recovered[0]}
    for _ in range(2):
        resumed = queue.claim(set())
        assert resumed is not None
        resumed_ids.add(resumed[0])
    assert {first[0], other[0]} <= resumed_ids
    assert len(resumed_ids) == 3
    queue.close()


def test_parallel_workers_retry_without_quarantining_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = inventory(tmp_path)
    barrier = threading.Barrier(2)
    calls: dict[str, int] = {}
    lock = threading.Lock()
    api = PooledGitHub(tmp_path / "github-cache", token="test")

    def process(
        api: PooledGitHub, repo: Repository, row: dict[str, Any], config: PipelineConfig, root: Path
    ) -> dict[str, Any]:
        task = repo.repo.replace("/", "__") + "-" + str(row["number"])
        with lock:
            calls[task] = calls.get(task, 0) + 1
        if row["number"] == 1 and calls[task] == 1:
            barrier.wait(timeout=5)
            if repo.repo == "owner0/repo":
                raise GitHubUnavailable("network", kind="transient")
        return {"task_id": task, "repo": repo.repo, "stage": "normalized", "reasons": []}

    monkeypatch.setattr(miner, "process_task", process)
    original = miner.WorkQueue.retry
    monkeypatch.setattr(
        miner.WorkQueue,
        "retry",
        lambda self, task, error, **kwargs: (
            original(self, task, error),
            self.db.execute("UPDATE jobs SET due=0 WHERE id=?", (task,)),
            self.db.commit(),
        ),
    )
    result = miner.fast_collect(config, tmp_path, max_tasks=4, workers=2, api=api)
    assert result["normalized"] == 4
    assert result["quarantined"] == 0
    assert calls["owner0__repo-1"] == 2
    assert not any("owner2" in task for task in calls)
    prior = calls.copy()
    miner.fast_collect(config, tmp_path, max_tasks=4, workers=2, api=api)
    assert calls == prior
    api.close()


@pytest.mark.parametrize(
    ("status", "payload", "kind"),
    [
        (401, {"message": "Bad credentials"}, "auth"),
        (404, {"message": "Not Found"}, "not_found"),
        (502, {"message": "Bad gateway"}, "transient"),
        (200, {"errors": [{"type": "INTERNAL"}]}, "transient"),
        (403, {"message": "API rate limit exceeded"}, "rate_limit"),
    ],
)
def test_http_error_classification_no_partial_cache(
    tmp_path: Path, status: int, payload: dict[str, Any], kind: str
) -> None:
    api = PooledGitHub(tmp_path, token="secret")
    api.client.close()
    api.client = httpx.Client(
        base_url="https://api.github.com/",
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json=payload)),
    )
    with pytest.raises(GitHubUnavailable) as error:
        api.query(["repos/owner/repo"])
    assert error.value.kind == kind
    assert not list(tmp_path.glob("*.json"))
    if kind == "rate_limit":
        with pytest.raises(GitHubUnavailable):
            api.query(["repos/another/repo"])
        assert api.requests == 1
    api.close()


def test_http_cache_and_graphql_share_original_keys(tmp_path: Path) -> None:
    api = PooledGitHub(tmp_path, token="test")
    api.client.close()
    requests: list[httpx.Request] = []

    def response(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert json.loads(request.content) == {"query": "{viewer{login}}"}
        return httpx.Response(200, json={"data": {"viewer": {"login": "test"}}})

    api.client = httpx.Client(
        base_url="https://api.github.com/", transport=httpx.MockTransport(response)
    )
    args = ["graphql", "-f", "query={viewer{login}}"]
    assert api.query(args) == api.query(args)
    assert len(requests) == 1
    assert api.cache_hits == 1
    api.close()


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (RuntimeError("Could not resolve host: github.com"), "git_fetch_failed"),
        (RuntimeError("Operation too slow"), "git_fetch_slow_transfer"),
        (RuntimeError("Unable to create shallow.lock"), "git_fetch_cache_lock"),
        (subprocess.TimeoutExpired("git", 600), "git_fetch_timeout"),
    ],
)
def test_git_fetch_failure_is_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, reason: str
) -> None:
    from gemma4_agent.data_pipeline import snapshot
    from gemma4_agent.data_pipeline.activity import Activity

    monkeypatch.setattr(snapshot, "activity", Activity())

    def fail(*args: object, **kwargs: object) -> str:
        raise failure

    monkeypatch.setattr(snapshot, "command", fail)
    with pytest.raises(GitHubUnavailable) as error:
        git(tmp_path, "fetch", "origin", "a" * 40)
    assert error.value.kind == "transient"
    assert snapshot.activity.report()["phase_errors"] == {reason: 1}


def test_command_timeout_stops_child_holding_output_pipe(tmp_path: Path) -> None:
    from gemma4_agent.data_pipeline.snapshot import command

    marker = tmp_path / "leaked-child"
    child = f"import time; from pathlib import Path; time.sleep(3); Path({str(marker)!r}).touch()"
    parent = f"import subprocess,time; subprocess.Popen([{sys.executable!r}, '-c', {child!r}]); time.sleep(30)"
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        command([sys.executable, "-c", parent], timeout=1)
    assert time.monotonic() - started < 3
    time.sleep(3)
    assert not marker.exists()


@pytest.mark.parametrize("mode", ["complete", "stalled", "endless"])
def test_command_extends_only_growing_transfers_with_a_hard_deadline(
    tmp_path: Path, mode: str
) -> None:
    from gemma4_agent.data_pipeline.snapshot import command

    pack = tmp_path / "pack"
    if mode == "stalled":
        script = f"from pathlib import Path; import time; Path({str(pack)!r}).write_bytes(b'x'); time.sleep(30)"
    else:
        count = 8 if mode == "complete" else 100
        script = (
            f"from pathlib import Path; import time; p=Path({str(pack)!r}); "
            f"[(p.write_bytes(b'x'*(i+1)),time.sleep(.08)) for i in range({count})]; print('done')"
        )

    def progress() -> int:
        return pack.stat().st_size if pack.exists() else 0

    started = time.monotonic()
    if mode == "complete":
        assert (
            command(
                [sys.executable, "-c", script], timeout=0.25, max_timeout=2, progress=progress
            ).strip()
            == "done"
        )
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            command(
                [sys.executable, "-c", script], timeout=0.25, max_timeout=0.65, progress=progress
            )
        assert time.monotonic() - started < 3


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_fetch_cleans_its_files_and_preserves_preexisting_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeout: bool
) -> None:
    from gemma4_agent.data_pipeline import snapshot

    packs = tmp_path / "objects/pack"
    packs.mkdir(parents=True)
    old_pack = packs / "tmp_pack_old"
    old_pack.write_bytes(b"old")
    old_lock = tmp_path / "packed-refs.lock"
    old_lock.write_text("old")
    ref = tmp_path / "refs/miner/fixes/fix.lock"
    ref.parent.mkdir(parents=True)

    def fail(*args: object, **kwargs: object) -> str:
        (tmp_path / "shallow.lock").touch()
        (tmp_path / "FETCH_HEAD.lock").touch()
        ref.touch()
        (packs / "tmp_pack_new").write_bytes(b"partial")
        if timeout:
            raise subprocess.TimeoutExpired("git", 600)
        raise RuntimeError("network failure")

    monkeypatch.setattr(snapshot, "command", fail)
    with pytest.raises(GitHubUnavailable):
        git(tmp_path, "fetch", "origin", "a" * 40 + ":refs/miner/fixes/fix")
    assert old_pack.read_bytes() == b"old"
    assert old_lock.read_text() == "old"
    assert not (tmp_path / "shallow.lock").exists()
    assert not (tmp_path / "FETCH_HEAD.lock").exists()
    assert not ref.exists()
    assert not (packs / "tmp_pack_new").exists()
    with (
        snapshot.fetch_guard(tmp_path, ("fetch", "origin")),
        pytest.raises(GitHubUnavailable),
        snapshot.fetch_guard(tmp_path, ("fetch", "origin")),
    ):
        pytest.fail("Concurrent fetch acquired the same cache")


def test_supervisor_restarts_failed_child_and_stops_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.data_pipeline import service

    class Child:
        def __init__(self, code: int) -> None:
            self.returncode = code
            self.pid = 123

        def poll(self) -> int:
            return self.returncode

    children = iter([Child(1), Child(0)])
    event = threading.Event()
    delays: list[float] = []
    monkeypatch.setattr(event, "wait", lambda delay: delays.append(delay))
    monkeypatch.setattr(service.threading, "Event", lambda: event)
    monkeypatch.setattr(service.signal, "signal", lambda *args: None)
    killed: list[int] = []
    monkeypatch.setattr(service.os, "killpg", lambda pid, sig: killed.append(pid))

    def popen(command: list[str], **kwargs: Any) -> Child:
        assert kwargs["start_new_session"] is True
        return next(children)

    monkeypatch.setattr(service.subprocess, "Popen", popen)
    assert service.supervise(["worker"], tmp_path) == 0
    assert delays == [10]
    assert killed == [123]
    report = json.loads((tmp_path / "supervisor-status.json").read_text())
    assert report["restarts"] == 1
    assert report["status"] == "complete"


def test_unexpected_error_is_parked_without_rejecting_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = inventory(tmp_path)
    api = PooledGitHub(tmp_path / "github-cache", token="test")

    def fail(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("implementation error")

    monkeypatch.setattr(miner, "process_task", fail)
    result = miner.fast_collect(config, tmp_path, max_tasks=2, workers=2, api=api)
    assert result["queue"] == {"blocked": 2}
    assert result["quarantined"] == 0
    assert not list((tmp_path / "status").glob("*.json"))
    api.close()


def test_tunnel_only_allows_github_and_preserves_opaque_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from gemma4_agent.data_pipeline.network_proxy import GitHubTunnel, TunnelServer

    original = socket.create_connection
    upstream, peer = socket.socketpair()
    received: list[bytes] = []

    def connect(address: tuple[str, int], timeout: int) -> socket.socket:
        assert address == ("api.github.com", 443)
        return upstream

    def echo() -> None:
        with peer:
            chunks = []
            while chunk := peer.recv(65536):
                chunks.append(chunk)
            received.append(b"".join(chunks))
            peer.sendall(b"\x00\xffopaque-response")

    monkeypatch.setattr(socket, "create_connection", connect)
    with TunnelServer(("127.0.0.1", 0), GitHubTunnel) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with original(("127.0.0.1", server.server_address[1]), timeout=3) as client:
                client.sendall(b"CONNECT example.com:443 HTTP/1.1\r\n\r\n")
                assert b"403" in client.recv(1024)
            echo_thread = threading.Thread(target=echo, daemon=True)
            echo_thread.start()
            with original(("127.0.0.1", server.server_address[1]), timeout=3) as client:
                client.sendall(b"CONNECT api.github.com:443 HTTP/1.1\r\n\r\n")
                assert b"200" in client.recv(1024)
                client.sendall(b"\xff\x00opaque-request")
                client.shutdown(socket.SHUT_WR)
                assert client.recv(1024) == b"\x00\xffopaque-response"
            echo_thread.join(timeout=3)
            assert received == [b"\xff\x00opaque-request"]
        finally:
            server.shutdown()
            thread.join(timeout=3)


@pytest.mark.parametrize("protected", ["pyproject.toml", "tests/conftest.py", "scripts/run.py"])
def test_protected_change_rejected_before_issue_queries_and_git_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protected: str
) -> None:
    from gemma4_agent.data_pipeline.collection import normalize
    from gemma4_agent.data_pipeline.github import GitHub
    from gemma4_agent.data_pipeline.quality import Quarantine

    api = GitHub(tmp_path / "cache")
    monkeypatch.setattr(
        api, "query", lambda args: {"merged": True, "user": {"type": "User"}, "changed_files": 3}
    )
    monkeypatch.setattr(
        api,
        "pages",
        lambda endpoint: [
            {"filename": "package/core.py"},
            {"filename": "tests/test_core.py"},
            {"filename": protected},
        ],
    )
    monkeypatch.setattr(
        api, "linked_issues", lambda *args: pytest.fail("Issue hydration must not run")
    )
    repo = Repository(repo="owner/repo", family="owner", pool="external_dev", domain="test")
    config = PipelineConfig(blocked_owners=[], repositories=[repo])
    with pytest.raises(Quarantine):
        normalize(
            api,
            repo,
            {"number": 1, "title": "Fix behavior"},
            {"license": {"spdx_id": "MIT"}},
            config,
            tmp_path,
        )


@pytest.mark.parametrize("needs_refetch", [False, True])
def test_incomplete_restored_git_cache_is_refetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, needs_refetch: bool
) -> None:
    from gemma4_agent.data_pipeline import snapshot

    fix = "a" * 40
    cache = tmp_path / "owner__repo"
    cache.mkdir()
    (cache / "HEAD").write_text("ref: refs/heads/main\n")
    calls: list[tuple[str, ...]] = []
    repaired = False

    def command(path: Path, *args: str) -> str:
        nonlocal repaired
        calls.append(args)
        if args[:2] == ("fetch", "--refetch") or (
            not needs_refetch and args[:2] == ("fetch", "--depth=2")
        ):
            repaired = True
        if args == ("cat-file", "-e", fix + "^{tree}") and not repaired:
            raise RuntimeError("fatal: unable to read tree")
        return ""

    monkeypatch.setattr(snapshot, "git", command)
    assert snapshot.fetch_fix(tmp_path, "owner/repo", fix) == cache
    assert repaired
    assert ("ls-tree", "-r", "--name-only", fix) in calls
    assert calls[-1] == ("update-ref", f"refs/miner/fixes/{fix}", fix)
    assert ("fetch", "--depth=2", "origin", f"{fix}:refs/miner/fixes/{fix}") in calls
    refetch = ("fetch", "--refetch", "--depth=2", "origin", f"{fix}:refs/miner/fixes/{fix}")
    assert (refetch in calls) == needs_refetch


@pytest.mark.parametrize("mark_shallow", [False, True])
def test_existing_cache_pins_fetch_head_for_future_negotiation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mark_shallow: bool
) -> None:
    from gemma4_agent.data_pipeline import snapshot
    from gemma4_agent.data_pipeline.snapshot import command, fetch_fix

    source = tmp_path / "source"
    source.mkdir()
    command(["git", "init", "--quiet", str(source)])
    (source / "LICENSE").write_text("MIT License\nPermission is hereby granted.\n")
    git(source, "add", "LICENSE")
    command(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "initial",
        ]
    )
    if mark_shallow:
        git(
            source,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "fix",
        )
    fix = git(source, "rev-parse", "HEAD").strip()
    cache = tmp_path / "owner__repo"
    cache.mkdir()
    git(cache, "init", "--bare", "--quiet")
    git(cache, "fetch", str(source), fix)
    if mark_shallow:
        (cache / "shallow").write_text(fix + "\n")
    original_git = snapshot.git

    def cached_git(path: Path, *args: str) -> str:
        if args and args[0] == "fetch" and "origin" in args:
            pytest.fail("Complete cached trees must not trigger a remote fetch")
        return original_git(path, *args)

    monkeypatch.setattr(snapshot, "git", cached_git)
    monkeypatch.setattr(
        snapshot.activity.downloads,
        "acquire",
        lambda *args, **kwargs: pytest.fail("Cached tasks must not wait for a download slot"),
    )
    with pytest.raises(RuntimeError):
        git(cache, "show-ref")
    assert fetch_fix(tmp_path, "owner/repo", fix) == cache
    assert git(cache, "show-ref").strip() == f"{fix} refs/miner/fixes/{fix}"
    if mark_shallow:
        parent = snapshot.commit_parents(cache, fix)[0]
        destination = tmp_path / "candidate/snapshot.tgz"
        destination.parent.mkdir()
        snapshot.build_snapshot(cache, parent, destination)
        assert git(destination.parent / "checkout", "rev-list", "--count", "HEAD").strip() == "1"
        assert not (destination.parent / "checkout/miner-fetch.lease").exists()
        import tarfile

        with tarfile.open(destination) as archive:
            assert ".git/miner-fetch.lease" not in archive.getnames()


def test_failed_fetch_releases_download_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.data_pipeline import snapshot
    from gemma4_agent.data_pipeline.activity import Activity

    tracker = Activity()
    tracker.downloads = threading.BoundedSemaphore(1)
    monkeypatch.setattr(snapshot, "activity", tracker)

    def missing(path: Path, *args: str) -> str:
        if args[0] == "cat-file":
            raise RuntimeError("Missing commit")
        if args[0] == "fetch":
            assert tracker.report()["active_phases"] == {"git_fetch": 1}
            assert not tracker.downloads.acquire(blocking=False)
            raise GitHubUnavailable("network", kind="transient")
        return ""

    monkeypatch.setattr(snapshot, "git", missing)
    with pytest.raises(GitHubUnavailable):
        snapshot.fetch_fix(tmp_path, "owner/repo", "a" * 40)
    assert tracker.downloads.acquire(blocking=False)
    tracker.downloads.release()
    assert tracker.report()["active_phases"] == {}


def test_queue_prioritizes_small_repos_without_dropping_large_or_reading_heldout(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tasks"
    root.mkdir()
    config = inventory(root)
    for repo, size in zip(config.repositories[:2], [90000, 50], strict=True):
        write_json(
            tmp_path / "repositories" / (repo.repo.replace("/", "__") + ".json"),
            {"pool": repo.pool, "metadata": {"diskUsage": size}},
        )
    heldout = tmp_path / "repositories/owner2__repo.json"
    heldout.write_text("DO NOT READ")
    # Exercise migration from the previous durable queue schema.
    import sqlite3

    with sqlite3.connect(root / "work.sqlite3") as db:
        db.execute(
            "CREATE TABLE jobs(id TEXT PRIMARY KEY, repo TEXT, row TEXT, state TEXT DEFAULT 'pending', "
            "attempts INTEGER DEFAULT 0,due REAL DEFAULT 0,error TEXT)"
        )
    queue = miner.WorkQueue(root)
    queue.seed(config, 4)
    first = queue.claim(set())
    assert first is not None
    assert first[1] == "owner1/repo"
    second = queue.claim({"owner1/repo"})
    assert second is not None
    assert second[1] == "owner0/repo"
    assert sum(queue.counts().values()) == 4
    queue.close()


def test_repeated_failures_do_not_starve_fresh_candidates(tmp_path: Path) -> None:
    config = inventory(tmp_path)
    queue = miner.WorkQueue(tmp_path)
    queue.seed(config, 4)
    queue.db.execute(
        "UPDATE jobs SET attempts=125,priority=1,error='transient' WHERE repo='owner0/repo'"
    )
    queue.db.execute("UPDATE jobs SET priority=9000 WHERE repo='owner1/repo'")
    queue.db.commit()
    fresh = queue.claim(set())
    assert fresh is not None
    assert fresh[1] == "owner1/repo"
    retry = queue.claim({"owner1/repo"})
    assert retry is not None
    assert retry[1] == "owner0/repo"
    assert sum(queue.counts().values()) == 4
    queue.close()


def test_small_retry_precedes_much_larger_fresh_repository(tmp_path: Path) -> None:
    config = inventory(tmp_path)
    queue = miner.WorkQueue(tmp_path)
    queue.seed(config, 4)
    queue.db.execute(
        "UPDATE jobs SET attempts=125,priority=4000,error='transient' WHERE repo='owner0/repo'"
    )
    queue.db.execute("UPDATE jobs SET priority=200000 WHERE repo='owner1/repo'")
    queue.db.commit()
    first = queue.claim(set())
    assert first is not None
    assert first[1] == "owner0/repo"
    assert sum(queue.counts().values()) == 4
    queue.close()


def test_activity_records_phase_even_on_failure() -> None:
    from gemma4_agent.data_pipeline.activity import Activity

    activity = Activity()

    def fail() -> None:
        with activity.phase("git_fetch"):
            assert activity.report()["active_phases"] == {"git_fetch": 1}
            raise RuntimeError("network")

    with pytest.raises(RuntimeError):
        fail()
    report = activity.report()
    assert report["active_phases"] == {}
    assert report["phase_completed"] == {"git_fetch": 1}


@pytest.mark.parametrize("limit", [1, 32, 128])
def test_git_download_limit_bounds_slots(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    from gemma4_agent.data_pipeline.activity import Activity

    monkeypatch.setenv("GEMMA4_GIT_DOWNLOADS", str(limit))
    tracker = Activity()
    for _ in range(limit):
        assert tracker.downloads.acquire(blocking=False)
    assert not tracker.downloads.acquire(blocking=False)
    tracker.downloads.release()
    assert tracker.downloads.acquire(blocking=False)
    assert tracker.report()["git_download_limit"] == limit


@pytest.mark.parametrize("limit", ["0", "129", "invalid"])
def test_invalid_git_download_limit_fails_instead_of_stalling(
    monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    from gemma4_agent.data_pipeline.activity import Activity

    monkeypatch.setenv("GEMMA4_GIT_DOWNLOADS", limit)
    with pytest.raises(ValueError, match="GEMMA4_GIT_DOWNLOADS"):
        Activity()


def test_git_routes_are_stable_and_do_not_change_api_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gemma4_agent.data_pipeline.snapshot import git_environment

    proxies = [f"http://127.0.0.1:{port}" for port in (19082, 19084, 19085, 19086)]
    monkeypatch.setenv("GEMMA4_GIT_PROXIES", json.dumps(proxies))
    monkeypatch.setenv("HTTPS_PROXY", "http://api-route:8080")
    routes: set[str] = set()
    for i in range(40):
        repo = tmp_path / f"owner__repo{i}"
        environment = git_environment(repo)
        assert environment is not None
        assert environment == git_environment(repo)
        assert environment["HTTPS_PROXY"] == environment["https_proxy"]
        routes.add(environment["HTTPS_PROXY"])
    assert routes == set(proxies)
    import os

    assert os.environ["HTTPS_PROXY"] == "http://api-route:8080"


@pytest.mark.parametrize("value", ["[]", '[""]', "{}", "[123]"])
def test_invalid_git_route_pool_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    from gemma4_agent.data_pipeline.snapshot import git_environment

    monkeypatch.setenv("GEMMA4_GIT_PROXIES", value)
    with pytest.raises(ValueError, match="GEMMA4_GIT_PROXIES"):
        git_environment(Path("repo"))


def test_network_circuit_requires_consecutive_failures(tmp_path: Path) -> None:
    api = PooledGitHub(tmp_path, token="test")
    api.client.close()

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("one stalled connection")

    api.client = httpx.Client(
        base_url="https://api.github.com/", transport=httpx.MockTransport(timeout)
    )
    try:
        for number in range(2):
            with pytest.raises(GitHubUnavailable):
                api.query([f"repos/owner/repo{number}"])
            assert api.pause_until == 0
        with pytest.raises(GitHubUnavailable):
            api.query(["repos/owner/repo3"])
        assert api.pause_until > 0
    finally:
        api.close()
