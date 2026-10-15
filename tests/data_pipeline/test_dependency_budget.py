import fcntl
import json
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline import dependency_budget as budgets
from gemma4_agent.data_pipeline import native_environment, package_builder, wheelhouse
from gemma4_agent.data_pipeline.environment import EnvironmentPlan
from gemma4_agent.data_pipeline.mass_verification import PackageNetwork, VerificationQueue
from gemma4_agent.data_pipeline.models import Candidate, sha256, write_json


def test_expired_budget_releases_slot_and_restores_outer_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    monkeypatch.setattr(budgets.time, "monotonic", lambda: clock[0])
    lock = threading.Lock()

    def expire() -> None:
        clock[0] = 11
        budgets.check_dependency_budget()

    with (
        pytest.raises(budgets.DependencyDeferred, match="time_budget"),
        budgets.dependency_budget(10),
        budgets.dependency_slot(lock),
    ):
        expire()
    assert not lock.locked()
    assert budgets.remaining_timeout(60) == 60


def test_busy_environment_yields_without_stealing_its_lock() -> None:
    class BusyLock:
        released = False

        def acquire(self, *, timeout: float) -> bool:
            assert 0 < timeout <= 5
            return False

        def release(self) -> None:
            self.released = True

    lock = BusyLock()
    with (
        pytest.raises(budgets.DependencyDeferred, match="shared_environment_busy"),
        budgets.dependency_budget(300),
        budgets.dependency_slot(lock),
    ):
        pytest.fail("A busy cache must not reserve a worker")
    assert not lock.released


def test_busy_file_lock_yields_within_wait_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(budgets.time, "monotonic", lambda: clock[0])

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(budgets.time, "sleep", sleep)
    with (
        (tmp_path / "lease.lock").open("a") as owner,
        (tmp_path / "lease.lock").open("a") as follower,
    ):
        fcntl.flock(owner, fcntl.LOCK_EX)
        with (
            pytest.raises(budgets.DependencyDeferred, match="shared_environment_busy"),
            budgets.dependency_budget(300),
        ):
            budgets.dependency_file_lock(follower)
    assert 5 <= clock[0] < 5.2


def test_busy_cache_retry_stays_in_normal_lane(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("gemma4_agent.data_pipeline.mass_verification.time.time", lambda: clock[0])
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    assert queue.claim()
    queue.defer(candidate.task_id, "shared_environment_busy", tmp_path / "evidence.json")
    assert queue.claim(lane="normal") is None
    clock[0] += 31
    job = queue.claim(lane="normal")
    assert job is not None
    assert job["budget_deferrals"] == 0


def test_completed_wheelhouse_bypasses_busy_network_slots_and_checks_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requirements = ["pkg==1"]
    key = sha256(json.dumps({"requirements": requirements, "pytorch_cpu": False, "policy": 2}))
    root = tmp_path / key
    root.mkdir()
    wheel = root / "pkg-1-py3-none-any.whl"
    wheel.write_bytes(b"frozen package")
    write_json(
        root / "complete.json",
        {"install": requirements, "files": {wheel.name: sha256(wheel.read_bytes())}},
    )

    class UnavailableSlots:
        def acquire(self, **_kwargs: Any) -> bool:
            pytest.fail("Ready wheelhouses must bypass download slots")

        def release(self) -> None:
            pytest.fail("No download slot was reserved")

    monkeypatch.setattr(wheelhouse, "_PACKAGE_SLOTS", UnavailableSlots())
    with budgets.dependency_budget(300, network_available=False):
        assert wheelhouse.prepare_wheelhouse(requirements, tmp_path, "proxy") == (
            root,
            requirements,
        )
    wheel.write_bytes(b"changed package")
    with pytest.raises(ValueError, match="Frozen wheel changed"):
        wheelhouse.prepare_wheelhouse(requirements, tmp_path, "proxy")


def test_package_outage_preserves_incomplete_cache_and_yields(
    tmp_path: Path,
) -> None:
    key = sha256(json.dumps({"requirements": ["pkg==1"], "pytorch_cpu": False, "policy": 2}))
    root = tmp_path / key
    root.mkdir()
    partial = root / "pkg.whl"
    partial.write_bytes(b"partial staging")
    with (
        pytest.raises(budgets.DependencyDeferred, match="package_network_unavailable"),
        budgets.dependency_budget(300, network_available=False),
    ):
        wheelhouse.prepare_wheelhouse(["pkg==1"], tmp_path, "proxy")
    assert partial.read_bytes() == b"partial staging"


def test_busy_health_probe_does_not_block_other_workers() -> None:
    network = PackageNetwork("proxy")
    network.checked = 1.0
    network.available = True
    with network.lock:
        assert network.healthy()
        network.available = False
        assert not network.healthy()


def test_package_deadline_reaps_container_and_keeps_timeout_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]
    monkeypatch.setattr(budgets.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(Path, "is_file", lambda _: True)
    calls = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1] == "run":
            assert kwargs["timeout"] == 10
            clock[0] = 11
            raise subprocess.TimeoutExpired(command, 10, output=b"completed downloads")
        assert kwargs["timeout"] == 30
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(package_builder.subprocess, "run", run)
    with (
        pytest.raises(budgets.DependencyDeferred, match="time_budget"),
        budgets.dependency_budget(10),
    ):
        package_builder.isolated_package_command(
            "registry/python@sha256:abc", "proxy", tmp_path, ["pip", "compile"]
        )
    name = calls[0][calls[0].index("--name") + 1]
    assert calls[1] == ["docker", "rm", "--force", name]
    assert (
        json.loads((tmp_path / "package-timeout.json").read_text())["stdout"]
        == "completed downloads"
    )


def test_deferred_queue_survives_restart_and_does_not_block_normal_lane(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("gemma4_agent.data_pipeline.mass_verification.time.time", lambda: clock[0])
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    assert queue.claim()
    queue.defer(candidate.task_id, "time_budget", tmp_path / "evidence.json")
    other = candidate.model_copy(update={"task_id": "other__repo-123"})
    queue.add(other)
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.recover()
    assert queue.report()["deferred_pending"] == 1
    normal = queue.claim(lane="normal")
    assert normal is not None
    assert normal["task_id"] == other.task_id
    assert queue.claim(lane="slow") is None
    clock[0] += 301
    assert queue.claim(lane="normal") is None
    slow = queue.claim(lane="slow")
    assert slow is not None
    assert slow["task_id"] == candidate.task_id
    assert slow["attempts"] == 2
    assert slow["budget_deferrals"] == 1
    queue.defer(candidate.task_id, "time_budget", tmp_path / "next-evidence.json")
    row = next(row for row in queue.rows() if row["task_id"] == candidate.task_id)
    assert row["ready_after"] == clock[0] + 600
    assert row["deferrals"] == 2


@pytest.mark.parametrize("change_inputs", [False, True])
def test_native_retry_resumes_profile_only_for_same_inputs(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch, change_inputs: bool
) -> None:
    versions = ["3.12.15", "3.13.16"]
    (tmp_path / "native-python-images.json").write_text(
        json.dumps([{"version": v, "image": "registry/python@sha256:" + v} for v in versions])
    )
    monkeypatch.setattr(
        native_environment,
        "infer_environment",
        lambda *_args, **_kwargs: EnvironmentPlan(["pkg"], ["tests"], {}, []),
    )
    calls = []

    def prepare(*_args: object, **kwargs: Any) -> tuple[Path, list[str]]:
        version = kwargs["python_version"]
        calls.append(version)
        if version == versions[0]:
            raise ValueError("No compatible wheel")
        if len(calls) == 2:
            raise budgets.DependencyDeferred("time_budget")
        return tmp_path / "wheels", ["pkg==1"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", prepare)

    def attempt(key: str) -> None:
        native_environment.prepare_native_environment(
            tmp_path / "snapshot.tgz",
            candidate,
            output=tmp_path,
            default_image="unused",
            proxy="proxy",
            extras=[],
            receipt=tmp_path / "receipt.json",
            progress_key=key,
        )

    with pytest.raises(budgets.DependencyDeferred):
        attempt("first-inputs")
    attempt("changed-inputs" if change_inputs else "first-inputs")
    assert calls[2:] == (versions if change_inputs else [versions[1]])


def test_initial_network_probe_does_not_report_followers_as_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor, wait
    from contextlib import nullcontext
    from types import SimpleNamespace

    entered, release = threading.Event(), threading.Event()
    calls = []

    class Opener:
        def open(self, _url: str, *, timeout: float):
            calls.append(timeout)
            entered.set()
            assert release.wait(timeout=2)
            return nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr("urllib.request.build_opener", lambda *_a: Opener())
    network = PackageNetwork("proxy")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(network.healthy)
        assert entered.wait(timeout=1)
        follower = pool.submit(network.healthy)
        assert not wait([follower], timeout=0.05).done
        release.set()
        assert first.result(timeout=1)
        assert follower.result(timeout=1)
    assert calls == [45]
    assert network.report()["status"] == "ready"
