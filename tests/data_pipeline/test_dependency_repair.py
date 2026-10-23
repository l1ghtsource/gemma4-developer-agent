import io
import json
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement

from gemma4_agent.data_pipeline import (
    dependency_audit,
    native_environment,
    package_builder,
    source_wheelhouse,
)
from gemma4_agent.data_pipeline.environment import (
    EnvironmentPlan,
    clean_requirement,
    expand_project_extras,
    infer_environment,
    poetry_requirement,
    poetry_requirements,
)
from gemma4_agent.data_pipeline.mass_verification import (
    VerificationQueue,
    environment_failure_state,
    run_mass,
)
from gemma4_agent.data_pipeline.models import Candidate
from gemma4_agent.data_pipeline.wheelhouse import choose_wheel


def make_snapshot(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_nested_dependency_groups_preserve_pins_and_local_workspace_sources(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    make_snapshot(
        path,
        {
            "pyproject.toml": b"""[project]
name = "library"
[dependency-groups]
dev = [{include-group = "unit_test"}]
unit-test = ["pytest>=9,<10", "dj-database-url>=3", {include-group = "shared"}]
shared = ["library-helper", "httpx; python_version>='3.12'"]
docs = ["unrelated-documentation-package"]
[tool.uv.sources]
library-helper = {workspace = true}
[tool.uv.workspace]
members = ["packages/*"]
""",
            "packages/helper/pyproject.toml": b'[project]\nname="library-helper"\ndependencies=["requests"]',
        },
    )
    plan = infer_environment(path, candidate)
    assert {"pytest<10,>=9", "dj-database-url>=3", "requests"} <= set(plan.requirements)
    assert any(value.startswith("httpx;") for value in plan.requirements)
    assert plan.install_paths == [".", "packages/helper"]
    assert "pytest>=7,<9" not in plan.requirements
    assert "library-helper" not in plan.requirements
    assert "unrelated-documentation-package" not in plan.requirements


@pytest.mark.parametrize(
    ("groups", "error"),
    [
        ('dev=[{include-group="missing"}]', "Missing dependency group"),
        ('dev=[{include-group="other"}]\nother=[{include-group="dev"}]', "Cyclic dependency group"),
    ],
)
def test_invalid_nested_dependency_groups_remain_unresolved(
    tmp_path: Path, candidate: Candidate, groups: str, error: str
) -> None:
    path = tmp_path / "snapshot.tgz"
    make_snapshot(
        path,
        {"pyproject.toml": ('[project]\nname="library"\n[dependency-groups]\n' + groups).encode()},
    )
    with pytest.raises(ValueError, match=error):
        infer_environment(path, candidate)


def test_self_referencing_test_extras_include_runtime_dependencies_without_pypi_self(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    make_snapshot(
        path,
        {
            "pyproject.toml": b"""[project]
name = "library"
dependencies = ["marshmallow>=3"]
[project.optional-dependencies]
django = ["dj-database-url", "dj-email-url", "django-cache-url"]
tests = ["library[django]", "pytest"]
dev = ["library[tests]"]
"""
        },
    )
    plan = infer_environment(path, candidate)
    assert {"dj-database-url", "dj-email-url", "django-cache-url"} <= set(plan.requirements)
    assert all(not value.startswith("library") for value in plan.requirements)


def test_workspace_dependencies_install_base_members_without_unrelated_packages(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    make_snapshot(
        path,
        {
            "pyproject.toml": b"""[project]
name = "library"
dependencies = ["requests"]
[dependency-groups]
dev = ["library-server", "windows-member; sys_platform == 'win32'"]
[tool.uv.sources]
library-server = {workspace = true}
library-sdk = {workspace = true}
library = {workspace = true}
windows-member = {workspace = true}
[tool.uv.workspace]
members = ["packages/*"]
""",
            "packages/server/pyproject.toml": b"""[project]
name = "library-server"
dependencies = ["library-sdk", "fastapi"]
""",
            "packages/sdk/pyproject.toml": b"""[project]
name = "library-sdk"
dependencies = ["library", "httpx"]
""",
            "packages/unrelated/pyproject.toml": b"""[project]
name = "unrelated"
dependencies = ["poison-package"]
""",
            "tests/test_api.py": b"def test_api(): pass",
        },
    )
    candidate.test_paths = ["tests/test_api.py"]
    candidate.production_paths = ["library/api.py"]
    plan = infer_environment(path, candidate)
    assert plan.install_paths == [".", "packages/sdk", "packages/server"]
    assert {"requests", "fastapi", "httpx"} <= set(plan.requirements)
    assert not any(value.startswith(("library", "poison-package")) for value in plan.requirements)
    assert any(value.startswith("windows-member;") for value in plan.requirements)


def test_missing_declared_workspace_member_is_not_replaced_from_registry(
    tmp_path: Path, candidate: Candidate
) -> None:
    path = tmp_path / "snapshot.tgz"
    make_snapshot(
        path,
        {
            "pyproject.toml": b"""[project]
name = "library"
dependencies = ["missing-member"]
[tool.uv.sources]
missing-member = {workspace = true}
[tool.uv.workspace]
members = ["packages/*"]
"""
        },
    )
    with pytest.raises(ValueError, match="Workspace dependency requires one base package"):
        infer_environment(path, candidate)


def test_self_extra_cycles_terminate_and_preserve_conditional_dependencies() -> None:
    result = expand_project_extras(
        ["library[a]; sys_platform == 'linux'"],
        {
            "library": {
                "a": ["library[b]", "first>=1; python_version < '3.13'"],
                "b": ["library[a]", "second"],
            }
        },
    )
    assert len(result) == 2
    first = next(Requirement(value) for value in result if value.startswith("first"))
    assert first.marker
    assert first.marker.evaluate({"sys_platform": "linux", "python_version": "3.12"})
    assert not first.marker.evaluate({"sys_platform": "darwin", "python_version": "3.12"})
    assert not first.marker.evaluate({"sys_platform": "linux", "python_version": "3.13"})


def test_conditional_poetry_preserves_target_markers_and_prereleases() -> None:
    variants = poetry_requirements(
        "pkg",
        [
            {"version": "^1.5rc4", "python": ">=3.13", "extras": ["speed"]},
            {"version": "~1.4,<=1.4.9", "python": "<3.13"},
        ],
    )
    old, new = {"python_full_version": "3.12.15"}, {"python_full_version": "3.13.16"}
    first, second = map(Requirement, variants)
    assert first.marker
    assert first.marker.evaluate(new)
    assert not first.marker.evaluate(old)
    assert second.marker
    assert second.marker.evaluate(old)
    assert not second.marker.evaluate(new)
    assert "1.5rc4" in first.specifier
    assert "2" not in first.specifier
    assert first.extras == {"speed"}
    assert "1.4.9" in second.specifier
    assert "1.4.10" not in second.specifier
    assert poetry_requirement("pkg", "^2.6a1") == "pkg>=2.6a1,<3"


def test_setup_file_dependencies_utf16_and_local_project_identity(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    make_snapshot(
        archive,
        {
            "setup.cfg": b"[metadata]\nname=local-project\n[options]\ninstall_requires=file: requirements.txt\npython_requires=>=3.13\n",
            "requirements.txt": "pytest==8.4.0\nlocal-project\n".encode("utf-16"),
            "examples/requirements.txt": b"example-only @ https://untrusted.invalid/pkg.whl",
        },
    )
    plan = infer_environment(archive, candidate)
    assert "pytest==8.4.0" in plan.requirements
    assert "local-project" not in plan.requirements
    assert plan.requires_python == [">=3.13"]
    assert "unrelated_requirements:examples/requirements.txt" in plan.warnings


def test_native_profile_selects_a_compatible_interpreter(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = [
        {"version": version, "image": "registry/python@sha256:" + version.replace(".", "")}
        for version in ["3.12.15", "3.13.16"]
    ]
    (tmp_path / "native-python-images.json").write_text(json.dumps(images))
    monkeypatch.setattr(
        native_environment,
        "infer_environment",
        lambda *_args, **_kwargs: EnvironmentPlan(
            ["pkg"], ["tests"], {}, [], requires_python=[">=3.13"]
        ),
    )
    calls = []

    def prepare(*_args: object, **kwargs: object) -> tuple[Path, list[str]]:
        calls.append(kwargs)
        return tmp_path / "wheels", ["pkg==1"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", prepare)
    result = native_environment.prepare_native_environment(
        tmp_path / "snapshot.tgz",
        candidate,
        output=tmp_path,
        default_image="unused",
        proxy="proxy",
        extras=[],
        receipt=tmp_path / "receipt.json",
    )
    assert result[-1] == "3.13.16"
    assert len(calls) == 1
    assert calls[0]["python_version"] == "3.13.16"
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["attempts"][0]["reason"] == "outside_repository_requires_python"


def test_wheel_selection_uses_the_selected_python_abi() -> None:
    wheels = [
        {"filename": f"pkg-1.0-cp{abi}-cp{abi}-manylinux_2_28_x86_64.whl"} for abi in [312, 313]
    ]
    assert "cp313" in choose_wheel(wheels, "3.13.16")["filename"]
    assert "cp312" in choose_wheel(wheels, "3.12.15")["filename"]
    older = [
        {"filename": f"pkg-1.0-cp38-cp38-manylinux_2_{minor}_x86_64.whl"} for minor in [40, 36, 28]
    ]
    assert "manylinux_2_36" in choose_wheel(older, "3.8.20", 36)["filename"]


def test_supplemental_python_constraint_selects_the_recorded_native_runtime(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(
        snapshot,
        {
            "pyproject.toml": b'[project]\nname="example"\nversion="0.0.1"\nrequires-python=">=3.7"\n'
        },
    )
    (tmp_path / "native-python-images.json").write_text(
        json.dumps(
            [
                {"version": "3.12.15", "image": "python@sha256:new"},
                {"version": "3.8.20", "image": "python@sha256:old", "glibc_minor": "36"},
            ]
        )
    )
    requests = []

    def prepare(
        requirements: list[str], *_args: object, **kwargs: object
    ) -> tuple[Path, list[str]]:
        requests.append((requirements, kwargs))
        return tmp_path, ["pip==25.0.1"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", prepare)
    result = native_environment.prepare_native_environment(
        snapshot,
        candidate,
        output=tmp_path,
        default_image="unused",
        proxy="proxy",
        extras=["python==3.8.20"],
        receipt=tmp_path / "receipt.json",
    )
    assert result[-1] == "3.8.20"
    assert len(requests) == 1
    assert "pip==25.0.1" in requests[0][0]
    assert "python==3.8.20" not in requests[0][0]
    assert requests[0][1]["glibc_minor"] == 36
    assert json.loads((tmp_path / "receipt.json").read_text())["runtime_constraints"] == [
        "==3.8.20"
    ]
    assert native_environment.supplemental_dependencies_hash(tmp_path, [candidate.task_id])
    before = native_environment.supplemental_dependencies_hash(tmp_path, [candidate.task_id])
    folder = tmp_path / "extra-dependencies"
    folder.mkdir()
    (folder / (candidate.task_id + ".json")).write_text('["python==3.8.20"]')
    assert (
        native_environment.supplemental_dependencies_hash(tmp_path, [candidate.task_id]) != before
    )


def test_poetry_unions_preserve_boundaries_and_excluded_versions() -> None:
    coverage = Requirement(poetry_requirement("coverage", "^5 || ^6"))
    assert "5" in coverage.specifier
    assert "6.9" in coverage.specifier
    assert "7" not in coverage.specifier
    assert "4.9" not in coverage.specifier
    with pytest.raises(ValueError, match="excluded boundary"):
        poetry_requirement("dataclasses", ">=0.6,<0.8 || >0.8,<1")
    with pytest.raises(ValueError, match="Disjoint"):
        poetry_requirement("pkg", "^1 || ^3")


def test_transient_dependency_downloads_retry_the_same_native_profile(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(snapshot, {"requirements.txt": b"pytest\n"})
    (tmp_path / "native-python-images.json").write_text(
        json.dumps([{"version": "3.12.15", "image": "python@sha256:test"}])
    )
    calls = []

    def prepare(*_args: object, **kwargs: object) -> tuple[Path, list[str]]:
        calls.append(kwargs)
        if len(calls) < 3:
            raise RuntimeError("Failed to download package within time budget; partial retained")
        return tmp_path, ["pytest==8.4.2"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", prepare)
    monkeypatch.setattr(native_environment.time, "sleep", lambda _seconds: None)
    native_environment.prepare_native_environment(
        snapshot,
        candidate,
        output=tmp_path,
        default_image="unused",
        proxy="proxy",
        extras=[],
        receipt=tmp_path / "receipt.json",
    )
    assert len(calls) == 3
    assert all(call["python_version"] == "3.12.15" for call in calls)
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["state"] == "dependencies_ready"
    assert [attempt["retry"] for attempt in receipt["attempts"]] == [1, 2]


def test_legacy_marker_and_version_spacing() -> None:
    requirement = Requirement(
        clean_requirement(
            'cffi @ https://github.com/python-cffi/cffi/archive/main.zip; python_version > "3.12"'
        )
    )
    assert requirement.marker
    assert not requirement.marker.evaluate({"python_version": "3.12"})
    assert requirement.marker.evaluate({"python_version": "3.13"})
    assert clean_requirement("transformers 4.3.0") == "transformers==4.3.0"


def test_poetry_resolution_tries_the_cartesian_product_of_source_alternatives(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(
        snapshot,
        {
            "pyproject.toml": b'[tool.poetry]\nname="example"\n[tool.poetry.dependencies]\na="^1 || ^3"\nb="^2 || ^4"\n'
        },
    )
    combinations = set()
    for branch in range(4):
        plan = infer_environment(snapshot, candidate, dependency_branch=branch)
        assert plan.dependency_branches == 4
        combinations.add(tuple(r for r in plan.requirements if r.startswith(("a<", "b<"))))
    assert len(combinations) == 4
    (tmp_path / "native-python-images.json").write_text(
        json.dumps([{"version": "3.12.15", "image": "python@sha256:test"}])
    )
    attempts = []

    def prepare(
        requirements: list[str], *_args: object, **_kwargs: object
    ) -> tuple[Path, list[str]]:
        attempts.append(requirements)
        if len(attempts) < 4:
            raise RuntimeError("No\n solution found")
        return tmp_path, ["a==3", "b==4"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", prepare)
    native_environment.prepare_native_environment(
        snapshot,
        candidate,
        output=tmp_path,
        default_image="unused",
        proxy="proxy",
        extras=[],
        receipt=tmp_path / "receipt.json",
    )
    assert len(attempts) == 4
    assert json.loads((tmp_path / "receipt.json").read_text())["dependency_branch"] == 3


def test_nested_requirement_paths_resolve_against_their_file(
    tmp_path: Path, candidate: Candidate
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(
        snapshot,
        {
            "pyproject.toml": b'[project]\nname="local-project"\nversion="0.0.1"\n',
            "tests/stress/requirements.txt": b"../..\npytest\n",
        },
    )
    plan = infer_environment(snapshot, candidate)
    assert all(not value.startswith(".") for value in plan.requirements)


def test_raw_metadata_cache_reuses_only_an_unchanged_snapshot(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot, cache = tmp_path / "snapshot.tgz", tmp_path / "metadata.json"
    make_snapshot(snapshot, {"requirements.txt": b"pytest==8.4.0\n"})
    first = infer_environment(snapshot, candidate, metadata_cache=cache)
    with monkeypatch.context() as context:

        def deny_read(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Unchanged snapshot was decompressed again")

        context.setattr(tarfile, "open", deny_read)
        assert infer_environment(snapshot, candidate, metadata_cache=cache) == first
    make_snapshot(snapshot, {"requirements.txt": b"pytest==8.4.2\n"})
    updated = infer_environment(snapshot, candidate, metadata_cache=cache)
    assert "pytest==8.4.2" in updated.requirements
    assert "pytest==8.4.0" not in updated.requirements


def test_custom_wheel_links_are_preserved_and_restricted(
    tmp_path: Path, candidate: Candidate
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(
        snapshot, {"requirements.txt": b"dgl < 2.0.0 -f https://data.dgl.ai/wheels/repo.html\n"}
    )
    plan = infer_environment(snapshot, candidate)
    assert "dgl<2.0.0" in plan.requirements
    assert "--find-links=https://data.dgl.ai/wheels/repo.html" in plan.requirements
    assert source_wheelhouse.has_source_requirements(plan.requirements)
    with pytest.raises(ValueError, match="approved HTTPS"):
        clean_requirement("--find-links=https://untrusted.invalid/wheels")


def test_timed_out_package_command_reaps_only_its_named_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "is_file", lambda _self: True)
    commands = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 600)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(package_builder.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        package_builder.isolated_package_command(
            "registry/python@sha256:abc", "proxy", tmp_path, ["pip", "compile"]
        )
    name = commands[0][commands[0].index("--name") + 1]
    assert commands[1] == ["docker", "rm", "--force", name]


def test_source_build_freezes_wheels_and_original_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build(
        _image: str, _proxy: str, root: Path, _args: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        (root / "built/pkg-1.2-py3-none-any.whl").write_bytes(b"frozen wheel")
        (root / "source.lock").write_text("pkg @ git+https://github.com/example/pkg@fixed-commit\n")
        return subprocess.CompletedProcess([], 0, "built", "")

    monkeypatch.setattr(source_wheelhouse, "isolated_package_command", build)
    root, pins = source_wheelhouse.build_source_wheelhouse(
        tmp_path,
        ["pkg @ git+https://github.com/example/pkg"],
        snapshot=None,
        image="registry/python@sha256:abc",
        proxy="proxy",
        python_version="3.12.15",
    )
    assert pins == ["pkg==1.2"]
    complete = json.loads((root / "complete.json").read_text())
    assert complete["source_lock_sha256"]
    assert complete["files"]["pkg-1.2-py3-none-any.whl"]
    assert complete["builder_image"] == "registry/python@sha256:abc"


@pytest.mark.parametrize(
    "message",
    [
        "fork: resource temporarily unavailable",
        "pthread_create failed",
        "failed to start shim",
        "mkdir /tmp/containerd: no space left on device",
        "pip install: [Errno 28] No space left on device",
        "OCI runtime create failed: unable to retrieve OCI runtime error",
        "failed to create shim task",
        "disk quota exceeded",
        "Cannot connect to the Docker daemon",
    ],
)
def test_infrastructure_failures_keep_tasks_pending_past_attempt_limit(message: str) -> None:
    assert environment_failure_state(RuntimeError(message), 10, 3) == "pending"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("pkg>=1.3.0<1.40", "pkg<1.40,>=1.3.0"),
        ("pkg>=0.1.8 <1.0.0", "pkg<1.0.0,>=0.1.8"),
        ("pkg>=4.37.*", "pkg>=4.37"),
        ("pkg<=2.16.*", "pkg<2.17"),
        ("pkg==2.0.0;", "pkg==2.0.0"),
    ],
)
def test_legacy_requirement_ranges_keep_their_declared_bounds(value: str, expected: str) -> None:
    assert clean_requirement(value) == expected


def test_local_poetry_sources_keep_markers_and_resolve_within_snapshot() -> None:
    from pathlib import PurePosixPath

    value = poetry_requirements(
        "library", {"path": "../..", "python": ">=3.13"}, root=PurePosixPath("runtimes/model")
    )[0]
    requirement = Requirement(value)
    assert requirement.url == "file:///tmp/repository/."
    assert requirement.marker
    assert requirement.marker.evaluate({"python_full_version": "3.13.16"})
    assert not requirement.marker.evaluate({"python_full_version": "3.12.15"})
    with pytest.raises(ValueError, match="escapes"):
        poetry_requirements("library", {"path": "../.."})


@pytest.mark.parametrize(
    "status",
    [
        {},
        {"phase": "metadata_complete", "total_tasks": 10, "states": {"dependencies_ready": 10}},
        {"phase": "complete", "total_tasks": 10, "states": {"dependencies_ready": 9}},
    ],
)
def test_repair_gate_keeps_mining_stopped_until_every_profile_is_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: dict[str, object]
) -> None:
    monkeypatch.setenv(
        "DOCKER_HOST", "unix:///data/projects/ryzhichkin/gemma4-miner/private-docker/docker.sock"
    )
    (tmp_path / "dependency-repair-gate.json").write_text("{}")
    (tmp_path / "dependency-audit").mkdir()
    (tmp_path / "dependency-audit/status.json").write_text(json.dumps(status))
    with pytest.raises(ValueError, match="remains paused"):
        run_mass(
            tmp_path / "source",
            tmp_path,
            tmp_path / "dedup",
            workers=1,
            proxy="proxy",
            debian=tmp_path,
            prior_roots=[],
            python_image="registry/python@sha256:abc",
        )
    assert not (tmp_path / "queue.sqlite3").exists()
    status = {
        "phase": "complete",
        "total_tasks": 10,
        "states": {"dependencies_ready": 10},
        "implementation_sha256": "current",
    }
    monkeypatch.setattr(
        "gemma4_agent.data_pipeline.mass_verification.implementation_hash", lambda: "current"
    )
    (tmp_path / "dependency-audit/status.json").write_text(json.dumps(status))
    (tmp_path / "dependency-repair-gate.json").write_text(
        json.dumps({"runtime_blockers": [{"requirement": "additional native interpreter"}]})
    )
    with pytest.raises(ValueError, match="remains paused"):
        run_mass(
            tmp_path / "source",
            tmp_path,
            tmp_path / "dedup",
            workers=1,
            proxy="proxy",
            debian=tmp_path,
            prior_roots=[],
            python_image="registry/python@sha256:abc",
        )
    assert not (tmp_path / "queue.sqlite3").exists()


def test_audit_preserves_all_queue_states_and_reuses_successful_metadata(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, output = tmp_path / "source", tmp_path / "output"
    output.mkdir()
    candidates = [
        candidate.model_copy(update={"task_id": name})
        for name in ["owner__good-1", "owner__bad-1", "owner__accepted-1"]
    ]
    queue = VerificationQueue(output / "queue.sqlite3")
    for item in candidates:
        queue.add(item)
        folder = source / "candidates" / item.task_id
        folder.mkdir(parents=True)
        (folder / "snapshot.tgz").write_bytes(b"frozen archive")
    queue.finish("owner__bad-1", "environment_blocked", None, "original evidence")
    queue.finish("owner__accepted-1", "native_accepted", None, "immutable accepted evidence")
    before = queue.rows()
    monkeypatch.setattr(dependency_audit, "development_candidates", lambda _source: candidates)
    calls = []

    def infer(_snapshot: Path, item: Candidate, **_kwargs: object) -> EnvironmentPlan:
        calls.append(item.task_id)
        if item.task_id == "owner__bad-1":
            raise ValueError("unresolved original source")
        return EnvironmentPlan(["pytest"], ["tests"], {}, [])

    monkeypatch.setattr(dependency_audit, "infer_environment", infer)
    for _ in range(2):
        status = dependency_audit.audit_dependencies(
            source, output, resolve=False, proxy="proxy", workers=2
        )
        assert status["total_tasks"] == 2
        assert status["states"] == {"metadata_ready": 1, "metadata_unresolved": 1}
        assert queue.rows() == before
    assert calls.count("owner__good-1") == 1
    assert calls.count("owner__bad-1") == 2
    assert "owner__accepted-1" not in calls


def test_unrelated_example_lock_does_not_override_runtime_lock(
    tmp_path: Path, candidate: Candidate
) -> None:
    archive = tmp_path / "snapshot.tgz"
    make_snapshot(
        archive,
        {
            "pyproject.toml": b'[project]\nname="project"\ndependencies=["pre-commit>=4.3"]\n',
            "requirements.txt": b"pre-commit==4.4.0\n",
            "requirements-examples.txt": b"pre-commit==4.3.0\n",
            "requirements-doc.txt": b"other-package==1.0\n",
        },
    )
    candidate.test_paths = ["tests/test_client.py"]
    plan = infer_environment(archive, candidate)
    assert "pre-commit==4.4.0" in plan.requirements
    assert "pre-commit==4.3.0" not in plan.requirements
    assert "other-package==1.0" not in plan.requirements
    candidate.test_paths = ["examples/test_client.py"]
    example_plan = infer_environment(archive, candidate)
    assert "pre-commit==4.3.0" in example_plan.requirements


@pytest.mark.parametrize(
    ("fallback", "relaxed", "package"),
    [("pytest>=7,<9", "pytest>=7", "pytest"), ("setuptools<81", "setuptools", "setuptools")],
)
@pytest.mark.parametrize("inferred", [False, True])
def test_resolver_relaxes_only_conflicting_inferred_defaults(
    tmp_path: Path,
    candidate: Candidate,
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
    relaxed: str,
    package: str,
    inferred: bool,
) -> None:
    plan = EnvironmentPlan(
        [fallback, "plugin"],
        ["tests"],
        {},
        [],
        fallback_requirements=[fallback] if inferred else [],
    )
    monkeypatch.setattr(native_environment, "infer_environment", lambda *_args, **_kwargs: plan)
    calls = []

    def resolve(requirements: list[str], *_args: object, **_kwargs: object):
        calls.append(list(requirements))
        if fallback in requirements:
            raise RuntimeError(
                f"dependency_resolution_failed: No solution found: {package} conflicts"
            )
        return tmp_path, [f"{package}==99", "plugin==1"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", resolve)
    arguments: dict[str, Any] = {
        "output": tmp_path,
        "default_image": "python@sha256:abc",
        "proxy": "proxy",
        "extras": [],
        "receipt": tmp_path / "receipt.json",
    }
    if inferred:
        result = native_environment.prepare_native_environment(
            tmp_path / "snapshot.tgz", candidate, **arguments
        )
        assert calls == [sorted([fallback, "plugin"]), sorted([relaxed, "plugin"])]
        assert relaxed in result[0].requirements
        record = json.loads((tmp_path / "receipt.json").read_text())
        assert record["attempts"][0]["relaxed_inferred_defaults"] == {fallback: relaxed}
        assert relaxed in record["requirements"]
    else:
        with pytest.raises(ValueError, match="No prepared native Python profile"):
            native_environment.prepare_native_environment(
                tmp_path / "snapshot.tgz", candidate, **arguments
            )
        assert len(calls) == 1
    assert plan.requirements == [fallback, "plugin"]


def test_supplemental_legacy_pip_replaces_only_inferred_fallback(
    tmp_path: Path, candidate: Candidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = EnvironmentPlan(
        ["pip==25.3", "build"], ["tests"], {}, [], fallback_requirements=["pip==25.3"]
    )
    monkeypatch.setattr(native_environment, "infer_environment", lambda *_args, **_kwargs: plan)
    calls = []

    def prepare(requirements: list[str], *_args: object, **_kwargs: object):
        calls.append(requirements)
        return tmp_path / "wheels", ["pip==25.0.1", "build==1"]

    monkeypatch.setattr(native_environment, "prepare_wheelhouse", prepare)
    native_environment.prepare_native_environment(
        tmp_path / "snapshot.tgz",
        candidate,
        output=tmp_path,
        default_image="registry/python@sha256:abc",
        proxy="proxy",
        extras=["pip==25.0.1"],
        receipt=tmp_path / "receipt.json",
    )
    assert calls == [["build", "pip==25.0.1"]]
    plan.fallback_requirements = []
    native_environment.prepare_native_environment(
        tmp_path / "snapshot.tgz",
        candidate,
        output=tmp_path,
        default_image="registry/python@sha256:abc",
        proxy="proxy",
        extras=["pip==25.0.1"],
        receipt=tmp_path / "receipt.json",
    )
    assert "pip==25.3" in calls[-1]


def test_declared_ci_devcontainer_dependencies_and_python_are_static_inputs(
    tmp_path: Path, candidate: Candidate
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(
        snapshot,
        {
            ".github/workflows/tests.yml": b"steps:\n - run: pip install -r .devcontainer/requirements.txt\n - run: grep FROM .devcontainer/Dockerfile\n",
            ".devcontainer/Dockerfile": b"FROM python:3.13.2-slim\nRUN never-execute-this\n",
            ".devcontainer/requirements.txt": b"-r requirements-tests.txt\nhomeassistant==2025.4.0\n",
            ".devcontainer/requirements-tests.txt": b"pytest-mock\npytest-homeassistant-custom-component==0.13.235\n",
            "examples/requirements.txt": b"unrelated-example-package\n",
        },
    )
    plan = infer_environment(snapshot, candidate)
    assert {
        "homeassistant==2025.4.0",
        "pytest-mock",
        "pytest-homeassistant-custom-component==0.13.235",
    } <= set(plan.requirements)
    assert plan.requires_python == ["==3.13.*"]
    assert "unrelated-example-package" not in plan.requirements
    assert ".github/workflows/tests.yml" in plan.metadata_hashes


def test_unreferenced_devcontainer_does_not_constrain_task_environment(
    tmp_path: Path, candidate: Candidate
) -> None:
    snapshot = tmp_path / "snapshot.tgz"
    make_snapshot(
        snapshot,
        {
            ".devcontainer/Dockerfile": b"FROM python:3.8\n",
            ".devcontainer/requirements.txt": b"unrelated-dev-service\n",
            ".github/workflows/requirements.yml": b"name: requirements check\n",
        },
    )
    plan = infer_environment(snapshot, candidate)
    assert plan.requires_python == []
    assert "unrelated-dev-service" not in plan.requirements
