from pathlib import Path
from typing import Literal

import pytest

from gemma4_agent.data_pipeline import environment_repair, mass_verification, stage
from gemma4_agent.data_pipeline.environment import EnvironmentPlan
from gemma4_agent.data_pipeline.models import Candidate, PipelineConfig, StageResult, write_json


def test_observed_repairs_use_base_evidence_and_preserve_existing_runtime(
    tmp_path: Path, candidate: Candidate
) -> None:
    root = tmp_path / "attempt"
    base = root / "candidates" / candidate.task_id / "verification/base-0/run.log"
    base.parent.mkdir(parents=True)
    base.write_text(
        "ModuleNotFoundError: No module named 'falcon'\n"
        "ImportError: libGL.so.1: cannot open shared object file\n"
        "redis.exceptions.ConnectionError: localhost:6379 Connection refused\n"
    )
    gold = base.parent.parent / "gold-0/run.log"
    gold.parent.mkdir()
    gold.write_text("ModuleNotFoundError: No module named 'quart'\n")
    runtime = tmp_path / "runtime-profiles" / (candidate.task_id + ".json")
    write_json(runtime, {"memory_gib": 6, "repository": {"environment": {"EXISTING": "1"}}})
    assert environment_repair.apply_observed_repairs(tmp_path, candidate, root)
    import json

    updated = json.loads(runtime.read_text())
    assert updated["memory_gib"] == 6
    assert updated["repository"]["environment"] == {"EXISTING": "1"}
    assert updated["repository"]["system_packages"] == ["libgl1", "redis-server"]
    assert updated["repository"]["services"] == ["redis"]
    extras = tmp_path / "extra-dependencies" / (candidate.task_id + ".json")
    assert json.loads(extras.read_text()) == ["falcon"]
    assert not environment_repair.apply_observed_repairs(tmp_path, candidate, root)


def test_repository_module_is_not_replaced_by_pypi_distribution(
    tmp_path: Path, candidate: Candidate
) -> None:
    candidate = candidate.model_copy(update={"repo": "pallets/flask"})
    log = tmp_path / "candidates" / candidate.task_id / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text("ModuleNotFoundError: No module named 'flask.new_api'")
    assert environment_repair.observed_repairs(tmp_path, candidate)["requirements"] == []


@pytest.mark.parametrize(
    ("tests", "exit_code", "state"),
    [
        ({"test_x": "pass"}, 0, "environment_ready"),
        ({"test_x": "skip"}, 0, "environment_unresolved"),
        ({}, 0, "environment_unresolved"),
        ({"test_x": "fail"}, 1, "environment_unresolved"),
    ],
)
def test_baseline_readiness_never_runs_hidden_tests_or_accepts_a_task(
    tmp_path: Path,
    candidate: Candidate,
    monkeypatch: pytest.MonkeyPatch,
    tests: dict[str, Literal["pass", "fail", "error", "skip"]],
    exit_code: int,
    state: str,
) -> None:
    checks = []
    monkeypatch.setattr(
        mass_verification,
        "prepare_native_environment",
        lambda *_a, **_k: (
            EnvironmentPlan([], ["tests"], {}, []),
            tmp_path,
            [],
            "python@sha256:test",
            "3.12",
        ),
    )
    monkeypatch.setattr(mass_verification, "prepare_candidate", lambda *_a: None)
    monkeypatch.setattr(mass_verification, "native_debian_repository", lambda *_a: tmp_path)
    monkeypatch.setattr(mass_verification, "pinned_base", lambda *_a: "python@sha256:test")
    monkeypatch.setattr(mass_verification, "check_assets", lambda *_a: checks.append("assets"))
    monkeypatch.setattr(mass_verification, "build_image", lambda *_a: ("sha256:image", "lock"))
    monkeypatch.setattr(mass_verification, "retire_image", lambda *_a, **kw: checks.append(kw))

    def execute(*args: object) -> StageResult:
        assert args[-2:] == ("base", 0)
        return StageResult(
            stage="base",
            repeat=0,
            exit_code=exit_code,
            tests=tests,
            log_sha256="log",
            junit_sha256="junit",
            elapsed_seconds=1,
        )

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Functional verifier must not run during baseline repair")

    monkeypatch.setattr(mass_verification, "execute_stage", execute)
    monkeypatch.setattr(mass_verification, "verify_candidate", forbidden)
    result, receipt, _ = mass_verification.process_job(
        candidate,
        {"attempts": 1},
        source=tmp_path,
        output=tmp_path,
        template=PipelineConfig(repositories=[], blocked_owners=[]),
        proxy="proxy",
        debian=tmp_path,
        max_attempts=3,
        code_hash="code",
        baseline_only=True,
        attempt_root=tmp_path / "readiness",
    )
    assert result == state
    assert receipt.name == "baseline-readiness.json"
    assert checks == ["assets", {"accepted": False}]
    assert '"functional_acceptance": false' in receipt.read_text()


def test_postgresql_cannot_start_as_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stage.os, "geteuid", lambda: 0)
    with pytest.raises(ValueError, match="runtime_user=postgres"):
        stage.start_services(["postgresql"])


def test_offline_redis_is_local_and_requires_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(
        stage.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs))
    )
    stage.start_services(["redis", "redis"])
    assert len(calls) == 2
    assert calls[0][0][:3] == ["redis-server", "--bind", "127.0.0.1"]
    assert calls[1] == (["redis-cli", "-h", "127.0.0.1", "ping"], {"check": True})
    with pytest.raises(ValueError, match="Unsupported"):
        stage.start_services(["external-service"])


def test_corrupt_baseline_evidence_cannot_be_reused(tmp_path: Path) -> None:
    from gemma4_agent.data_pipeline.models import sha256

    folder = tmp_path / "candidates/owner__repo-1/verification/base-0"
    folder.mkdir(parents=True)
    (folder / "run.log").write_text("baseline passed")
    (folder / "junit.xml").write_text("junit")
    receipt = tmp_path / "baseline-readiness.json"
    write_json(
        receipt,
        {
            "task_id": "owner__repo-1",
            "state": "environment_ready",
            "baseline": {"log_sha256": sha256("baseline passed"), "junit_sha256": sha256("junit")},
        },
    )
    record = {"receipt": str(receipt)}
    environment_repair.check_readiness_evidence(record)
    (folder / "run.log").write_text("modified")
    with pytest.raises(ValueError, match="evidence changed"):
        environment_repair.check_readiness_evidence(record)


@pytest.mark.parametrize("phase", ["partial", "checking_baselines", "complete"])
def test_mining_cannot_resume_with_unresolved_baselines(tmp_path: Path, phase: str) -> None:
    from scripts.data_pipeline.repair_environments import resume_ready_corpus

    write_json(
        tmp_path / "environment-readiness/status.json",
        {
            "phase": phase,
            "total_tasks": 2,
            "states": {"environment_ready": 1, "environment_unresolved": 1},
        },
    )
    result = resume_ready_corpus(
        tmp_path, tmp_path, "proxy", tmp_path / "absent-launch.json", project_root=tmp_path
    )
    assert result["resumed"] is False
    assert not (tmp_path / "queue.sqlite3").exists()


@pytest.mark.parametrize("defer_first", [False, True])
def test_full_readiness_audit_preserves_queue_and_reuses_verified_baselines(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch, defer_first: bool
) -> None:
    from types import SimpleNamespace

    from gemma4_agent.data_pipeline.models import sha256

    source, output = tmp_path / "source", tmp_path / "output"
    output.mkdir()
    queue = mass_verification.VerificationQueue(output / "queue.sqlite3")
    items = [candidate.model_copy(update={"task_id": f"owner__repo-{i}"}) for i in range(4)]
    for item in items:
        queue.add(item)
    queue.finish(items[0].task_id, "native_accepted", None, "accepted evidence")
    queue.finish(items[1].task_id, "functional_quarantine", None, "functional evidence")
    before = queue.rows()
    (output / "stop-after-active-jobs").touch()
    write_json(
        source / "config.json", PipelineConfig(repositories=[], blocked_owners=[]).model_dump()
    )
    write_json(output / "launch.json", {"python_image": "python@sha256:pinned"})
    monkeypatch.setattr(environment_repair, "development_candidates", lambda _: items)
    monkeypatch.setattr(environment_repair, "maintain_builder_cache", lambda _: None)
    monkeypatch.setattr(
        environment_repair.shutil, "disk_usage", lambda _: SimpleNamespace(free=1000 * 1024**3)
    )
    calls = []

    def baseline(item: Candidate, _row: dict, **kwargs: object) -> tuple[str, Path, str]:
        first = item.task_id not in calls
        calls.append(item.task_id)
        if defer_first and first:
            from gemma4_agent.data_pipeline.dependency_budget import DependencyDeferred

            raise DependencyDeferred("shared_environment_busy")
        assert kwargs["baseline_only"] is True
        root = kwargs["attempt_root"]
        assert isinstance(root, Path)
        folder = root / "candidates" / item.task_id / "verification/base-0"
        folder.mkdir(parents=True)
        (folder / "run.log").write_text("passed")
        (folder / "junit.xml").write_text("junit")
        receipt = root / "baseline-readiness.json"
        write_json(
            receipt,
            {
                "task_id": item.task_id,
                "state": "environment_ready",
                "baseline": {
                    "log_sha256": sha256("passed"),
                    "junit_sha256": sha256("junit"),
                },
            },
        )
        return "environment_ready", receipt, "baseline only"

    monkeypatch.setattr(environment_repair, "process_job", baseline)
    for _ in range(2):
        report = environment_repair.repair_environments(
            source, output, proxy="proxy", debian=tmp_path, workers=2
        )
        assert report["phase"] == "complete"
        assert report["states"] == {"environment_ready": 2}
        assert report["functional_acceptance"] is False
        assert queue.rows() == before
    assert sorted(calls) == sorted([items[2].task_id, items[3].task_id] * (2 if defer_first else 1))


def test_workflow_stops_before_baseline_checks_when_system_preparation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    calls = []

    def apply(*_args: object, **kwargs: object) -> dict:
        assert kwargs["apply_only"] is True
        calls.append("observed")
        return {"changed_tasks": 1}

    def fail(*_args: object) -> None:
        calls.append("system")
        raise ValueError("unavailable signed package")

    monkeypatch.setattr(environment_repair, "repair_environments", apply)
    monkeypatch.setattr(environment_repair, "prepare_repair_system_packages", fail)
    with pytest.raises(ValueError, match="unavailable signed package"):
        environment_repair.repair_workflow(
            tmp_path,
            tmp_path,
            proxy="proxy",
            debian=tmp_path,
            workers=2,
            launch_path=tmp_path / "launch.json",
            project_root=tmp_path,
        )
    assert calls == ["observed", "system"]
    status = json.loads((tmp_path / "environment-readiness/workflow.json").read_text())
    assert status["phase"] == "repair_failed"
    assert status["miner_paused"] is True


def test_required_baseline_gate_cannot_be_bypassed_by_per_task_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_json(
        tmp_path / "dependency-repair-gate.json",
        {
            "mode": "per_task",
            "require_baseline_readiness": True,
        },
    )
    monkeypatch.setenv("DOCKER_HOST", "unix:///gemma4-miner/private-docker/docker.sock")
    with pytest.raises(ValueError, match="Mining remains paused"):
        mass_verification.run_mass(
            tmp_path,
            tmp_path,
            tmp_path,
            workers=2,
            proxy="proxy",
            debian=tmp_path,
            python_image="python@sha256:pinned",
            prior_roots=[],
        )
    assert not (tmp_path / "queue.sqlite3").exists()


@pytest.mark.parametrize(
    ("failure", "requirement"),
    [
        ("fixture 'mocker' not found", "pytest-mock"),
        ("fixture 'fs' not found", "pyfakefs"),
        ("ModuleNotFoundError: No module named 'black'", "black"),
        ("ModuleNotFoundError: No module named 'skimage'", "scikit-image"),
        ("ModuleNotFoundError: No module named 'omegaconf'", "omegaconf"),
        ("ModuleNotFoundError: No module named 'networkx'", "networkx"),
        ("ModuleNotFoundError: No module named 'ruamel.yaml'", "ruamel.yaml"),
        ("ModuleNotFoundError: No module named 'sanic_testing.testing'", "sanic-testing"),
        ("ModuleNotFoundError: No module named 'jwt'", "PyJWT"),
        ("ModuleNotFoundError: No module named 'google'", None),
        ("ImportError: No module named 'dj_database_url'", "dj-database-url"),
        ("The widget requires the babel package be installed.", "Babel"),
        ("ImportError: No module named 'unknown_private_module'", None),
        ("from google import genai\nModuleNotFoundError: No module named 'google'", "google-genai"),
        (
            "from google.cloud import storage\nModuleNotFoundError: No module named 'google'",
            "google-cloud-storage",
        ),
        (
            "import google.generativeai as genai\nModuleNotFoundError: No module named 'google.generativeai'",
            "google-generativeai",
        ),
        (
            "from azure import identity\nModuleNotFoundError: No module named 'azure'",
            "azure-identity",
        ),
        ("from google import private_library\nModuleNotFoundError: No module named 'google'", None),
        ("fixture 'unknown_private_fixture' not found", None),
        ("ModuleNotFoundError: No module named 'unknown_private_module'", None),
    ],
)
def test_observed_test_dependencies_are_explicit_and_baseline_only(
    tmp_path: Path, candidate: Candidate, failure: str, requirement: str | None
) -> None:
    log = tmp_path / "candidates" / candidate.task_id / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text(failure)
    hidden = log.parent.parent / "test_only-0/run.log"
    hidden.parent.mkdir()
    hidden.write_text("fixture 'benchmark' not found")
    assert mass_verification.missing_packages(tmp_path, baseline_only=True) == (
        [requirement] if requirement else []
    )


def test_local_source_import_repair_never_replaces_or_modifies_source(
    tmp_path: Path, candidate: Candidate
) -> None:
    import json

    from tests.data_pipeline.test_mass_verification import snapshot

    candidate = candidate.model_copy(
        update={"production_paths": ["custom_components/integration/core.py"]}
    )
    folder = tmp_path / "attempt/candidates" / candidate.task_id
    log = folder / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text("ModuleNotFoundError: No module named 'integration'")
    archive = folder / "snapshot.tgz"
    snapshot(
        archive,
        {
            "custom_components/integration/__init__.py": "# original source",
            "custom_components/integration/core.py": "",
            "tests/fixtures/integration/__init__.py": "# misleading fixture",
        },
    )
    before = archive.read_bytes()
    assert environment_repair.apply_observed_repairs(tmp_path, candidate, tmp_path / "attempt")
    runtime = json.loads(
        (tmp_path / "runtime-profiles" / (candidate.task_id + ".json")).read_text()
    )
    assert (
        runtime["repository"]["environment"]["PYTHONPATH"]
        == "/workspace:/workspace/src:/workspace/custom_components"
    )
    assert archive.read_bytes() == before
    assert not environment_repair.apply_observed_repairs(tmp_path, candidate, tmp_path / "attempt")


@pytest.mark.parametrize(
    ("declaration", "expected"),
    [
        ("[testenv]\ncommands=python -m django test --settings=tests.settings", True),
        ("[testenv]\nsetenv=DJANGO_SETTINGS_MODULE=tests.settings", True),
        ("[testenv]\nsetenv=DJANGO_SETTINGS_MODULE=missing.settings", False),
        (
            "[testenv]\nsetenv=DJANGO_SETTINGS_MODULE=tests.settings\n OTHER=--settings=other.settings",
            False,
        ),
    ],
)
def test_django_repair_uses_unambiguous_base_config_and_existing_settings(
    tmp_path: Path, candidate: Candidate, declaration: str, expected: bool
) -> None:
    import json

    from tests.data_pipeline.test_mass_verification import snapshot

    root = tmp_path / "attempt"
    folder = root / "candidates" / candidate.task_id
    log = folder / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text("settings are not configured. Define DJANGO_SETTINGS_MODULE")
    archive = folder / "snapshot.tgz"
    snapshot(
        archive,
        {
            "tox.ini": declaration,
            "tests/settings.py": "SECRET_KEY='original-test-setting'",
            "tests/fixtures/tox.ini": "DJANGO_SETTINGS_MODULE=fixture.settings",
        },
    )
    before = archive.read_bytes()
    assert environment_repair.apply_observed_repairs(tmp_path, candidate, root) == expected
    if expected:
        runtime = tmp_path / "runtime-profiles" / (candidate.task_id + ".json")
        assert json.loads(runtime.read_text())["repository"]["environment"] == {
            "DJANGO_SETTINGS_MODULE": "tests.settings"
        }
        assert json.loads(
            (tmp_path / "extra-dependencies" / (candidate.task_id + ".json")).read_text()
        ) == ["pytest-django"]
        assert not environment_repair.apply_observed_repairs(tmp_path, candidate, root)
    assert archive.read_bytes() == before


def test_postgresql_url_repair_requires_driver_and_preserves_explicit_settings(
    tmp_path: Path, candidate: Candidate
) -> None:
    import json

    log = tmp_path / "attempt/candidates" / candidate.task_id / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text("WARNING: No DATABASE_URL environment variable set")
    root = tmp_path / "attempt"
    write_json(root / "environment-plan.json", {"requirements": ["psycopg2-binary==2.9.9"]})
    profile = tmp_path / "runtime-profiles" / (candidate.task_id + ".json")
    write_json(
        profile,
        {"memory_gib": 6, "repository": {"environment": {"DATABASE_URL": "postgresql://existing"}}},
    )
    assert environment_repair.apply_observed_repairs(tmp_path, candidate, root)
    runtime = json.loads(profile.read_text())
    assert runtime["runtime_user"] == "postgres"
    assert runtime["repository"]["services"] == ["postgresql"]
    assert runtime["repository"]["environment"]["DATABASE_URL"] == "postgresql://existing"
    assert runtime["memory_gib"] == 6


def test_old_forwardref_api_failure_selects_compatible_python_without_source_patch(
    tmp_path: Path, candidate: Candidate
) -> None:
    log = tmp_path / "candidates" / candidate.task_id / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        "TypeError: ForwardRef._evaluate() missing 1 required keyword-only argument: 'recursive_guard'"
    )
    assert environment_repair.observed_repairs(tmp_path, candidate)["requirements"] == [
        "python<3.11"
    ]


@pytest.mark.parametrize("already_repaired", [False, True])
def test_miner_retries_new_baseline_repairs_and_preserves_unresolved_results(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch, already_repaired: bool
) -> None:
    from gemma4_agent.data_pipeline.models import Verification

    root = tmp_path / "attempts" / candidate.task_id / "1"
    log = root / "candidates" / candidate.task_id / "verification/base-0/run.log"
    log.parent.mkdir(parents=True)
    log.write_text("fixture 'mocker' not found")
    if already_repaired:
        write_json(tmp_path / "extra-dependencies" / (candidate.task_id + ".json"), ["pytest-mock"])
    stage_result = StageResult(
        stage="base",
        repeat=0,
        exit_code=1,
        tests={"test_x": "error"},
        log_sha256="log",
        junit_sha256="junit",
        elapsed_seconds=1,
    )
    record = Verification(
        task_id=candidate.task_id,
        status="quarantine",
        reasons=["baseline_environment_unhealthy"],
        image_id="image",
        base_image_digest="base",
        platform="linux/amd64",
        install_lock_sha256="lock",
        config_sha256="config",
        candidate_sha256="candidate",
        implementation_sha256="code",
        stages=[stage_result],
    )
    monkeypatch.setattr(
        mass_verification,
        "prepare_native_environment",
        lambda *_a, **_k: (
            EnvironmentPlan([], ["tests"], {}, []),
            tmp_path,
            [],
            "python@sha256:test",
            "3.12",
        ),
    )
    monkeypatch.setattr(mass_verification, "prepare_candidate", lambda *_a: None)
    monkeypatch.setattr(mass_verification, "native_debian_repository", lambda *_a: tmp_path)
    monkeypatch.setattr(mass_verification, "pinned_base", lambda *_a: "python@sha256:test")
    monkeypatch.setattr(mass_verification, "retire_image", lambda *_a, **_k: None)
    monkeypatch.setattr(mass_verification, "verify_candidate", lambda *_a, **_k: record)
    state, receipt, _detail = mass_verification.process_job(
        candidate,
        {"attempts": 1},
        source=tmp_path,
        output=tmp_path,
        template=PipelineConfig(repositories=[], blocked_owners=[]),
        proxy="proxy",
        debian=tmp_path,
        max_attempts=3,
        code_hash="code",
        attempt_root=root,
    )
    assert state == ("environment_blocked" if already_repaired else "pending")
    assert receipt.name == "verification.json"
    assert log.read_text() == "fixture 'mocker' not found"
