import io
import json
import sqlite3
import subprocess
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest

from gemma4_agent.data_pipeline import mass_verification
from gemma4_agent.data_pipeline.environment import infer_environment, setup_requirements
from gemma4_agent.data_pipeline.mass_verification import (
    VerificationQueue,
    maintain_builder_cache,
    retire_image,
    retry_image_cleanup,
)
from gemma4_agent.data_pipeline.models import (
    Candidate,
    PipelineConfig,
    Repository,
    StageResult,
    write_json,
)
from gemma4_agent.data_pipeline.network_proxy import GitHubTunnel, PackageTunnel
from gemma4_agent.data_pipeline.wheelhouse import choose_wheel, locked_packages


def snapshot(path: Path, files: dict[str, str]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, text in files.items():
            data = text.encode()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_concurrent_status_writes_use_independent_atomic_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "package-network.json"
    barrier = threading.Barrier(8)
    original = Path.replace

    def simultaneous_replace(path: Path, destination: Path) -> Path:
        if destination == target:
            barrier.wait(timeout=5)
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", simultaneous_replace)
    values = [{"writer": i, "payload": [i] * 100} for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda value: write_json(target, value), values))
    assert json.loads(target.read_text()) in values
    assert list(tmp_path.glob("*.tmp")) == []


def test_static_environment_inference_never_executes_setup(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    sentinel = tmp_path / "executed"
    snapshot(
        archive,
        {
            "pyproject.toml": '[build-system]\nrequires=["flit-core<4"]\n[project]\ndependencies=["httpx>=0.20"]\n[project.optional-dependencies]\ntest=["hypothesis", "ruff"]\n',
            "setup.py": f'open({str(sentinel)!r}, "w").write("executed")\nsetup(install_requires=["packaging>=20"])',
            "requirements/tests.in": "pytest\ntrio\n",
            "requirements/tests.txt": "pytest==7.0\ntrio==0.22\n",
            "../requirements.txt": "dangerous-url @ https://evil.invalid/package.whl",
        },
    )
    candidate.test_paths = ["pkg/tests/test_api.py"]
    plan = infer_environment(archive, candidate)
    assert not sentinel.exists()
    assert plan.pytest_args == ["pkg/tests/test_api.py"]
    assert {
        "flit-core<4",
        "httpx>=0.20",
        "packaging>=20",
        "hypothesis",
        "trio",
        "pytest",
    } <= set(plan.requirements)
    assert "ruff" not in plan.requirements
    assert "trio==0.22" not in plan.requirements


def test_setup_literal_variables_are_read_without_running_source() -> None:
    assert setup_requirements(
        'deps=["a>=1"]\nsetup(install_requires=deps,extras_require={"test":["b"],"docs":["c"]})'
    ) == ["a>=1", "b"]


def test_hashed_requirement_continuations_preserve_markers(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    digest = "a" * 64
    text = 'asgiref==3.8.1 ; python_version >= "3.8" and python_version < "4.0" \\\n'
    text += f"    --hash=sha256:{digest} \\\n    --hash=sha256:{'b' * 64}\n"
    snapshot(archive, {"requirements.txt": text})
    plan = infer_environment(archive, candidate)
    assert 'asgiref==3.8.1; python_version >= "3.8" and python_version < "4.0"' in plan.requirements
    assert not any("--hash" in value or "\\" in value for value in plan.requirements)


def test_dependency_urls_require_a_separate_builder(tmp_path: Path, candidate: Candidate) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(archive, {"requirements.txt": "package @ https://untrusted.invalid/wheel.whl"})
    with pytest.raises(ValueError, match="Dependency URL"):
        infer_environment(archive, candidate)


def test_queue_claims_are_atomic_and_resume_preserves_outcomes(
    tmp_path: Path, candidate: Candidate
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    for i in range(40):
        queue.add(candidate.model_copy(update={"task_id": f"owner__repo-{i:03}"}))
    with ThreadPoolExecutor(max_workers=8) as pool:
        claimed = list(pool.map(lambda _: queue.claim(), range(40)))
    assert len({row["task_id"] for row in claimed if row}) == 40
    queue.finish("owner__repo-000", "native_accepted", Path("/evidence"), "verified")
    queue.finish("owner__repo-001", "environment_blocked", None, "missing external service")
    queue.recover()
    report = queue.report()
    assert report["states"] == {"native_accepted": 1, "environment_blocked": 1, "pending": 38}
    assert not report["complete_execution"]
    next_job = queue.claim()
    assert next_job is not None
    assert next_job["attempts"] == 2
    with pytest.raises(ValueError, match="candidate changed"):
        queue.add(
            candidate.model_copy(
                update={"task_id": "owner__repo-000", "problem_statement": "changed"}
            )
        )


@pytest.mark.parametrize(
    "detail",
    [mass_verification.INFRASTRUCTURE_RETRY_DETAIL, "Failed to fetch: connection refused"],
)
def test_infrastructure_retries_back_off_and_leave_normal_workers_available(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch, detail: str
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(mass_verification.time, "time", lambda: clock[0])
    path = tmp_path / "queue.sqlite3"
    queue = VerificationQueue(path)
    queue.add(candidate)
    evidence = tmp_path / "verification.json"
    evidence.write_text('{"reasons": ["baseline_environment_unhealthy"]}')
    before = evidence.read_bytes()
    assert queue.claim()
    for retry, delay in enumerate([60, 120, 240, 480, 960, 1920, 3600, 3600], 1):
        queue.finish(candidate.task_id, "pending", evidence, detail)
        queue = VerificationQueue(path)
        queue.recover()
        row = next(row for row in queue.rows() if row["task_id"] == candidate.task_id)
        assert row["infrastructure_deferrals"] == retry
        assert row["ready_after"] == clock[0] + delay
        assert queue.claim(lane="slow") is None
        clock[0] += delay
        if retry >= 3:
            assert queue.claim(lane="normal") is None
            assert queue.report()["infrastructure_retry_pending"] == 1
            other = candidate.model_copy(update={"task_id": f"healthy__repo-{retry}"})
            queue.add(other)
            healthy = queue.claim(lane="normal")
            assert healthy is not None
            assert healthy["task_id"] == other.task_id
            queue.finish(other.task_id, "native_accepted", evidence, "verified")
        job = queue.claim(lane="slow")
        assert job is not None
        assert job["task_id"] == candidate.task_id
    assert evidence.read_bytes() == before
    queue.finish(candidate.task_id, "native_accepted", evidence, "verified")
    row = next(row for row in queue.rows() if row["task_id"] == candidate.task_id)
    assert row["infrastructure_deferrals"] == 0
    assert row["ready_after"] == 0
    assert queue.report()["complete_execution"]


def test_dependency_repair_progress_resets_infrastructure_retry_lane(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1000.0]
    monkeypatch.setattr(mass_verification.time, "time", lambda: clock[0])
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    for _ in range(3):
        assert queue.claim(lane="slow")
        queue.finish(
            candidate.task_id, "pending", None, mass_verification.INFRASTRUCTURE_RETRY_DETAIL
        )
        clock[0] = queue.rows()[0]["ready_after"]
    assert queue.claim(lane="slow")
    queue.finish(
        candidate.task_id, "pending", None, "Retry with observed missing third-party modules: foo"
    )
    job = queue.claim(lane="normal")
    assert job is not None
    assert job["task_id"] == candidate.task_id
    assert job["infrastructure_deferrals"] == 0


@pytest.mark.parametrize("abort", [False, True])
def test_queue_connections_close_and_preserve_transaction_semantics(
    tmp_path: Path, candidate: Candidate, abort: bool
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    with queue.connect() as connection:
        connection.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
    try:
        with queue.connect() as transaction:
            transaction.execute("UPDATE jobs SET state='environment_blocked'")
            if abort:
                raise ValueError("abort transaction")
    except ValueError:
        pass
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        transaction.execute("SELECT 1")
    assert queue.rows()[0]["state"] == ("pending" if abort else "environment_blocked")


def test_queue_polling_does_not_retain_open_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = sqlite3.connect
    connections: list[sqlite3.Connection] = []

    def connect(path: Path, *, timeout: int) -> sqlite3.Connection:
        connection = original(path, timeout=timeout, check_same_thread=False)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", connect)
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: queue.report(), range(256)))
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


@pytest.mark.parametrize(
    "error", [OSError("daemon unavailable"), subprocess.TimeoutExpired("docker", 180)]
)
def test_cache_maintenance_failure_is_recorded_without_changing_queue(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    before = queue.rows()
    monkeypatch.setenv("DOCKER_HOST", "unix:///miner/private-docker/docker.sock")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(subprocess, "run", fail)
    maintain_builder_cache(tmp_path)
    record = json.loads((tmp_path / "last-cache-maintenance.json").read_text())
    assert record["returncode"] is None
    assert type(error).__name__ in record["error"]
    assert queue.rows() == before
    assert queue.claim() is not None


@pytest.mark.parametrize(("free_gib", "reserve"), [(250, "20GB"), (600, "80GB")])
def test_cache_maintenance_reserves_less_space_when_disk_is_low(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, free_gib: int, reserve: str
) -> None:
    monkeypatch.setenv("DOCKER_HOST", "unix:///miner/private-docker/docker.sock")
    monkeypatch.setattr(
        mass_verification.shutil, "disk_usage", lambda _: SimpleNamespace(free=free_gib * 1024**3)
    )
    calls = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "pruned", "")

    monkeypatch.setattr(subprocess, "run", run)
    maintain_builder_cache(tmp_path)
    assert calls[0][-1] == reserve
    assert (
        json.loads((tmp_path / "last-cache-maintenance.json").read_text())["reserved_space"]
        == reserve
    )


def test_image_removal_failure_is_deferred_after_preserving_accepted_archive(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "attempt"
    tag = "gemma4-data:" + candidate.task_id + "-abcd"
    image_id = "sha256:" + "a" * 64
    write_json(
        root / "candidates" / candidate.task_id / "build/image.json",
        {"tag": tag, "image_id": image_id},
    )
    archive = tmp_path / "image-archives" / (candidate.task_id + "-" + "a" * 12 + ".tar.gz")
    archive.parent.mkdir()
    archive.write_bytes(b"retained archive")

    def fail(command: list[str], **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, command, stderr="image is in use")

    monkeypatch.setattr(subprocess, "run", fail)
    retire_image(root, candidate, tmp_path, accepted=True)
    assert json.loads((root / "image-archive.json").read_text())["image_id"] == image_id
    receipts = list((tmp_path / "image-cleanup").glob("*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["state"] == "pending"


def test_compaction_failure_preserves_verified_archive_and_cleanup(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "attempt"
    image_id = "sha256:" + "a" * 64
    write_json(
        root / "candidates" / candidate.task_id / "build/image.json",
        {
            "tag": "gemma4-data:" + candidate.task_id + "-abcd",
            "image_id": image_id,
        },
    )
    archive = tmp_path / "image-archives" / (candidate.task_id + "-" + "a" * 12 + ".tar.gz")
    archive.parent.mkdir()
    archive.write_bytes(b"verified original")
    write_json(tmp_path / "shared-image-storage.json", {"enabled": True})

    def fail(*args, **kwargs):
        raise ValueError("Stored archive encoder cannot reproduce original bytes")

    monkeypatch.setattr(mass_verification, "compact_image_archive", fail)
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0)
    )
    retire_image(root, candidate, tmp_path, accepted=True)
    assert archive.read_bytes() == b"verified original"
    assert json.loads((root / "image-archive.json").read_text())["image_id"] == image_id
    assert (tmp_path / "image-compaction-errors" / (candidate.task_id + ".json")).exists()


@pytest.mark.parametrize("replacement", [False, True])
def test_cleanup_removes_only_the_recorded_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: bool
) -> None:
    image_id = "sha256:" + "a" * 64
    tag = "gemma4-data:owner__repo-1-abcd"
    receipt = tmp_path / "image-cleanup/pending.json"
    write_json(receipt, {"task_id": "owner__repo-1", "tag": tag, "image_id": image_id})
    commands = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        value = "sha256:" + "b" * 64 if replacement else image_id
        return subprocess.CompletedProcess(command, 0, value + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    retry_image_cleanup(tmp_path)
    assert not receipt.exists()
    assert len(commands) == (1 if replacement else 2)
    if not replacement:
        assert commands[1] == ["docker", "image", "rm", tag]


def test_wheel_selection_uses_python312_linux_not_controller_platform() -> None:
    def wheel(name: str) -> dict[str, object]:
        return {"filename": name, "yanked": False}

    mac = wheel("pkg-1.0-cp313-cp313-macosx_14_0_arm64.whl")
    linux = wheel("pkg-1.0-cp312-cp312-manylinux_2_17_x86_64.whl")
    universal = wheel("pkg-1.0-py3-none-any.whl")
    assert choose_wheel([mac, universal, linux]) is linux
    with pytest.raises(ValueError, match=r"No Python 3\.12"):
        choose_wheel([mac])


@pytest.mark.parametrize("text", ["pkg>=1", "-e pkg", 'pkg==1; sys_platform == "darwin"', ""])
def test_dependency_lock_rejects_unresolved_inputs(text: str) -> None:
    with pytest.raises(ValueError, match=r"Resolver|Empty dependency"):
        locked_packages(text)


def test_package_proxy_allows_source_hosts_without_expanding_discovery_access() -> None:
    assert {"pypi.org:443", "files.pythonhosted.org:443"} <= PackageTunnel.allowed_hosts
    assert PackageTunnel.allowed_hosts - {"pypi.org:443", "files.pythonhosted.org:443"} == {
        "download.pytorch.org:443",
        "download-r2.pytorch.org:443",
        "github.com:443",
        "gitlab.com:443",
        "tzrec.oss-accelerate.aliyuncs.com:443",
        "feature-store-py.oss-accelerate.aliyuncs.com:443",
        "data.dgl.ai:443",
        "storage.googleapis.com:443",
        "deb.debian.org:443",
        "conda.anaconda.org:443",
        "codeload.github.com:443",
        "objects.githubusercontent.com:443",
        "release-assets.githubusercontent.com:443",
    }
    assert "pypi.org:443" not in GitHubTunnel.allowed_hosts


def test_environment_ignores_alternate_python_locks_and_adds_editable_backend(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "pyproject.toml": '[build-system]\nrequires=["hatchling"]\nbuild-backend="hatchling.build"\n',
            "requirements/tests.in": "pytest\ntrio",
            "requirements/tests37.txt": "pluggy==1.2.0\ntrio==0.22.2",
        },
    )
    plan = infer_environment(archive, candidate)
    assert "editables==0.5" in plan.requirements
    assert "pluggy==1.2.0" not in plan.requirements
    assert "trio==0.22.2" not in plan.requirements


def test_environment_selects_one_python312_matrix_lock(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "tests/requirements/requirements.in": "django\nrequests",
            "tests/requirements/py310-django42.txt": "django==4.2.16",
            "tests/requirements/py312-django42.txt": "django==4.2.16",
            "tests/requirements/py312-django51.txt": "django==5.1.1",
            "tests/requirements/py313-django51.txt": "django==5.1.2",
        },
    )
    plan = infer_environment(archive, candidate)
    assert "django==5.1.1" in plan.requirements
    assert "django==4.2.16" not in plan.requirements
    assert "django==5.1.2" not in plan.requirements


@pytest.mark.parametrize(
    ("constraint", "expected"),
    [
        ("^1.2.3", "pkg>=1.2.3,<2"),
        ("^0.2.3", "pkg>=0.2.3,<0.3"),
        ("~1.2.3", "pkg>=1.2.3,<1.3"),
        ("1.2", "pkg==1.2"),
    ],
)
def test_poetry_semver_bounds(constraint: str, expected: str) -> None:
    from gemma4_agent.data_pipeline.environment import poetry_requirement

    assert poetry_requirement("pkg", constraint) == expected


def test_environment_retries_keep_accepted_results(tmp_path: Path, candidate: Candidate) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    assert queue.claim() is not None
    queue.finish(candidate.task_id, "environment_blocked", Path("/attempt-1"), "missing dependency")
    assert queue.report()["complete_attempts"]
    assert not queue.report()["complete_execution"]
    queue.retry_environments()
    retried = queue.claim()
    assert retried is not None
    assert retried["attempts"] == 2
    queue.finish(candidate.task_id, "native_accepted", Path("/attempt-2"), "passed")
    queue.retry_environments()
    assert queue.report()["complete_execution"]
    assert queue.claim() is None


@pytest.mark.parametrize("retry_state", ["pending", "environment_blocked", "internal_error"])
def test_explicit_environment_retry_clears_scheduling_without_losing_evidence(
    tmp_path: Path, candidate: Candidate, retry_state: str
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    states = [retry_state, "native_accepted", "functional_quarantine"]
    evidence = tmp_path / "prior.json"
    evidence.write_text('{"prior": "preserved"}')
    for index, state in enumerate(states):
        task = candidate.model_copy(update={"task_id": f"owner__repo-{index}"})
        queue.add(task)
        with queue.connect() as db:
            db.execute(
                "UPDATE jobs SET state=?,attempts=17,ready_after=?,deferrals=8,"
                "budget_deferrals=2,infrastructure_deferrals=7,result_path=?,detail=? "
                "WHERE task_id=?",
                (state, mass_verification.time.time() + 3600, str(evidence), "prior", task.task_id),
            )
    before = queue.rows()
    queue.retry_environments()
    after = queue.rows()
    assert after[1:] == before[1:]
    assert after[0] == {
        **before[0],
        "state": "pending",
        "ready_after": 0,
        "deferrals": 0,
        "budget_deferrals": 0,
        "infrastructure_deferrals": 0,
    }
    job = queue.claim(lane="normal")
    assert job is not None
    assert job["task_id"] == "owner__repo-0"
    assert job["attempts"] == 18
    assert evidence.read_text() == '{"prior": "preserved"}'


def test_new_test_file_uses_predeclared_existing_baseline(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "tests/test_existing.py": "def test_existing(): pass",
            "pyproject.toml": "[project]\ndependencies=[]",
        },
    )
    candidate.test_paths = ["tests/test_new.py"]
    plan = infer_environment(archive, candidate)
    assert plan.base_pytest_args == ["tests/test_existing.py"]
    assert plan.pytest_args == ["tests/test_existing.py", "tests/test_new.py"]


def test_changed_existing_file_is_the_baseline_without_reading_gold(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "tests/test_changed.py": "def test_existing(): pass",
            "tests/test_unrelated.py": 'raise RuntimeError("external service")',
        },
    )
    candidate.test_paths = ["tests/test_changed.py"]
    plan = infer_environment(archive, candidate)
    assert plan.base_pytest_args == plan.pytest_args == ["tests/test_changed.py"]


def test_cpu_index_accepts_only_requested_version_with_declared_hash() -> None:
    from gemma4_agent.data_pipeline.package_index import cpu_index_wheels

    digest = "a" * 64
    text = f'<a href="https://download.pytorch.org/whl/cpu/torch-2.7.1%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl#sha256={digest}">wheel</a>'
    wheels = cpu_index_wheels(text, "torch", "2.7.1+cpu")
    assert wheels[0]["digests"]["sha256"] == digest
    assert cpu_index_wheels(text, "torch", "2.6.0+cpu") == []
    with pytest.raises(ValueError, match="SHA256"):
        cpu_index_wheels(text.replace(f"#sha256={digest}", ""), "torch", "2.7.1+cpu")


@pytest.mark.parametrize("functional_failure", [True, False])
def test_early_rejection_preserves_both_repeats_for_valid_tasks(
    tmp_path: Path,
    candidate: Candidate,
    monkeypatch: pytest.MonkeyPatch,
    functional_failure: bool,
) -> None:
    from gemma4_agent.data_pipeline import verification

    calls = []
    profile = Repository(
        repo=candidate.repo, family=candidate.family, pool="external_dev", domain="cli"
    )
    config = PipelineConfig(repositories=[profile], blocked_owners=[])
    monkeypatch.setattr(verification, "check_assets", lambda *_: None)
    monkeypatch.setattr(verification, "build_image", lambda *_: ("image", "lock"))

    def execute(*args: object) -> StageResult:
        stage, repeat = str(args[-2]), int(str(args[-1]))
        calls.append((stage, repeat))
        tests: dict[str, Literal["pass", "fail", "error", "skip"]] = {
            "tests/test_x.py::old": "pass"
        }
        if stage != "base":
            tests["tests/test_x.py::new"] = (
                "fail" if stage == "test_only" and functional_failure else "pass"
            )
        return StageResult(
            stage=stage,
            repeat=repeat,
            exit_code=int("fail" in tests.values()),
            tests=tests,
            log_sha256="log",
            junit_sha256="junit",
            elapsed_seconds=1,
        )

    monkeypatch.setattr(verification, "execute_stage", execute)
    record = verification.verify_candidate(
        candidate,
        profile,
        tmp_path,
        config,
        "base",
        duplicate_reason=None,
        config_hash="config",
        code_hash="code",
        stop_unhealthy_base=True,
        stop_invalid_first_repeat=True,
    )
    assert len(calls) == (6 if functional_failure else 2)
    assert record.status == ("accepted" if functional_failure else "quarantine")


@pytest.mark.parametrize(
    ("message", "attempts", "expected"),
    [
        (
            "dependency_resolution_failed: No solution found: platform incompatible",
            1,
            "environment_blocked",
        ),
        (
            "isolated_dependency_resolution_failed: requirements unsatisfiable",
            1,
            "environment_blocked",
        ),
        ("dependency_resolution_failed: Failed to fetch: timed out", 9, "pending"),
        ("SSL: EOF occurred in violation of protocol", 9, "pending"),
        ("Connection reset by peer", 9, "pending"),
        ("dependency_resolution_failed: temporary metadata failure", 1, "pending"),
        ("dependency_resolution_failed: temporary metadata failure", 3, "environment_blocked"),
    ],
)
def test_environment_retry_preserves_network_failures_and_stops_impossible_pins(
    message: str, attempts: int, expected: str
) -> None:
    from gemma4_agent.data_pipeline.mass_verification import environment_failure_state

    assert environment_failure_state(RuntimeError(message), attempts, 3) == expected


def test_project_tool_pins_are_preserved(tmp_path: Path, candidate: Candidate) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "requirements.txt": "pytest==8.3.3\nsetuptools<70\npytest-homeassistant-custom-component==0.13.193"
        },
    )
    plan = infer_environment(archive, candidate)
    assert "pytest==8.3.3" in plan.requirements
    assert "setuptools<70" in plan.requirements
    assert "pytest==8.4.2" not in plan.requirements
    assert "setuptools==80.9.0" not in plan.requirements
    assert plan.install_paths == []


def test_monorepo_only_installs_the_task_package(tmp_path: Path, candidate: Candidate) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "packages/core/pyproject.toml": '[project]\nname="core"\ndependencies=["httpx<1"]',
            "packages/demo/pyproject.toml": '[project]\nname="demo"\ndependencies=["httpx>=1"]',
            "packages/demo/requirements.txt": "broken-package @ https://example.invalid/x.whl",
            "packages/core/tests/test_core.py": "",
        },
    )
    candidate.test_paths = ["packages/core/tests/test_core.py"]
    candidate.production_paths = ["packages/core/src/core.py"]
    plan = infer_environment(archive, candidate)
    assert plan.install_paths == ["packages/core"]
    assert "httpx<1" in plan.requirements
    assert "httpx>=1" not in plan.requirements


def test_setup_bom_and_poetry_compatible_release() -> None:
    from gemma4_agent.data_pipeline.environment import poetry_requirement

    assert setup_requirements('\ufeffsetup(install_requires=["httpx"])') == ["httpx"]
    assert poetry_requirement("pkg", "~=1.2") == "pkg~=1.2"


def test_invalid_nested_metadata_fixture_does_not_block_root_package(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "pyproject.toml": '[project]\nname="core"\ndependencies=["packaging"]',
            "tests/fixtures/bad/pyproject.toml": '[project]\ndependencies=["unfinished"',
        },
    )
    plan = infer_environment(archive, candidate)
    assert plan.install_paths == ["."]
    assert "packaging" in plan.requirements
    assert "invalid_pyproject_fixture:tests/fixtures/bad/pyproject.toml" in plan.warnings


def test_typecheck_requirements_are_not_runtime_inputs(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    snapshot(
        archive,
        {
            "requirements/requirements-test.txt": "pytest==8.3.3",
            "requirements/requirements-mypy.txt": "pytest -c requirements-test.txt",
        },
    )
    plan = infer_environment(archive, candidate)
    assert "pytest==8.3.3" in plan.requirements


def test_verified_baseline_priority_does_not_bypass_queue_holds_or_cooldowns(
    tmp_path: Path, candidate: Candidate
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    warm = candidate.model_copy(update={"task_id": "owner__warm-1"})
    cold = candidate.model_copy(update={"task_id": "owner__cold-2"})
    queue.add(warm)
    queue.add(cold)
    with queue.connect() as db:
        db.execute("UPDATE jobs SET attempts=100 WHERE task_id=?", (warm.task_id,))
    job = queue.claim(preferred_task_ids={warm.task_id})
    assert job
    assert job["task_id"] == warm.task_id
    queue.finish(warm.task_id, "pending", None, mass_verification.INFRASTRUCTURE_RETRY_DETAIL)
    other = queue.claim(preferred_task_ids={warm.task_id})
    assert other
    assert other["task_id"] == cold.task_id
    queue.finish(cold.task_id, "functional_quarantine", None, "functional evidence")
    assert queue.claim({warm.task_id}, preferred_task_ids={warm.task_id}) is None
    assert {row["state"] for row in queue.rows()} == {"pending", "functional_quarantine"}


def test_low_capacity_waits_and_recovers_without_mutating_queue(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = VerificationQueue(tmp_path / "queue.sqlite3")
    queue.add(candidate)
    before = queue.rows()
    stop = threading.Event()
    free = [199]
    observed = []
    monkeypatch.setattr(
        mass_verification.shutil, "disk_usage", lambda _: SimpleNamespace(free=free[0] * 1024**3)
    )

    def recover(timeout: float | None = None) -> bool:
        assert timeout == 10
        observed.append(json.loads((tmp_path / "capacity-stop.json").read_text()))
        free[0] = 201
        return False

    monkeypatch.setattr(stop, "wait", recover)
    assert mass_verification.wait_for_capacity(tmp_path, 200, stop)
    assert observed[0]["automatic_resume"] is True
    assert observed[0]["available_gib"] == 199
    assert not (tmp_path / "capacity-stop.json").exists()
    assert queue.rows() == before


@pytest.mark.parametrize("stop_kind", ["event", "marker"])
def test_capacity_wait_honors_shutdown_without_claiming_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_kind: str
) -> None:
    stop = threading.Event()
    monkeypatch.setattr(
        mass_verification.shutil, "disk_usage", lambda _: SimpleNamespace(free=199 * 1024**3)
    )

    def shutdown(timeout: float | None = None) -> bool:
        if stop_kind == "event":
            stop.set()
            return True
        (tmp_path / "stop-after-active-jobs").touch()
        return False

    monkeypatch.setattr(stop, "wait", shutdown)
    assert not mass_verification.wait_for_capacity(tmp_path, 200, stop)
    assert not (tmp_path / "queue.sqlite3").exists()
