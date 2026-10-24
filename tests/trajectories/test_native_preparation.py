import base64
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.native_preparation import (
    SOURCE_WHEEL_COMMAND,
    SourceBuildPlan,
    preparation_profile,
    pyproject_query_command,
    source_build_plan,
    version_file_query_command,
)
from gemma4_agent.trajectories.sandbox import CommandResult, NativeSandbox


@pytest.fixture
def scm_project() -> bytes:
    return (
        b'[build-system]\nbuild-backend="setuptools.build_meta"\n'
        b'[tool.setuptools_scm]\nwrite_to="package/_version.py"\n'
    )


@pytest.mark.parametrize("key", ["write_to", "version_file"])
def test_original_explicit_scm_python_file_selects_local_build(
    key: str, scm_project: bytes
) -> None:
    original = scm_project.replace(b"write_to", key.encode())
    assert source_build_plan(original) == SourceBuildPlan("package/_version.py")


@pytest.mark.parametrize(
    "data",
    [b"", b'[project]\nname="fixture"', b"[tool.setuptools_scm]\nversion_scheme='no-guess-dev'"],
)
def test_absent_version_file_directive_does_not_request_a_build(data: bytes) -> None:
    assert source_build_plan(data) is None


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/tmp/version.py",
        "../version.py",
        "package/../version.py",
        "package//version.py",
        ".git/version.py",
        "tests/_version.py",
        "package/test_version.py",
        "conftest.py",
        "package/version.txt",
        "package/version.py;touch marker",
        "package\\version.py",
    ],
)
def test_unsupported_scm_targets_refuse_without_a_fallback(path: str, scm_project: bytes) -> None:
    project = scm_project.replace(b'"package/_version.py"', json.dumps(path).encode())
    with pytest.raises(ValueError, match="Unsupported SCM version-file path"):
        source_build_plan(project)


@pytest.mark.parametrize(
    "change",
    [b'\nversion_file="package/_version.py"', b"\nwrite_to=3"],
)
def test_conflicting_or_invalid_declarations_refuse(change: bytes, scm_project: bytes) -> None:
    project = (
        scm_project + change
        if b"version_file" in change
        else scm_project.replace(b'write_to="package/_version.py"', change.strip())
    )
    with pytest.raises(ValueError, match=r"Ambiguous SCM|Unsupported SCM"):
        source_build_plan(project)


@pytest.mark.parametrize("backend", ["custom_backend", "hatchling.build"])
def test_other_backends_do_not_trigger_generic_build_dispatch(
    backend: str, scm_project: bytes
) -> None:
    with pytest.raises(ValueError, match="Unsupported SCM build backend"):
        source_build_plan(scm_project.replace(b"setuptools.build_meta", backend.encode()))


@pytest.mark.parametrize("value", [False, {}, "other", None])
def test_unknown_preparation_profiles_refuse(value: object) -> None:
    with pytest.raises(ValueError, match="Unsupported native preparation profile"):
        preparation_profile(value)


@pytest.fixture
def bounded_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scm_project: bytes
) -> tuple[NativeSandbox, list[str], dict[str, Any], Path]:
    receipts = tmp_path / "private-receipts"
    sandbox = NativeSandbox(
        "unix:///unused",
        "declared-owner",
        preparation="bounded_native_v1",
        preparation_directory=receipts,
    )
    calls = []
    state: dict[str, Any] = {
        "present": False,
        "wheel_exit": 0,
        "query_exit": 0,
        "project": scm_project,
        "project_present": True,
        "generate": True,
        "change_configuration": False,
    }

    def execute(container: str, command: str, *, timeout: int | None = None) -> CommandResult:
        calls.append(command)
        if command == pyproject_query_command():
            return CommandResult(
                state["query_exit"],
                json.dumps(
                    {"present": True, "bytes_b64": base64.b64encode(state["project"]).decode()}
                    if state["project_present"]
                    else {"present": False}
                ),
                "Permission denied" if state["query_exit"] else "",
            )
        if command == version_file_query_command(SourceBuildPlan("package/_version.py")):
            return CommandResult(
                0, json.dumps({"present": state["present"], "sha256": "a" * 64}), ""
            )
        if command == SOURCE_WHEEL_COMMAND:
            state["present"] = state["generate"]
            if state["change_configuration"]:
                state["project"] += b"\n# changed configuration\n"
            return CommandResult(state["wheel_exit"], "declared build output", "build failed")
        return CommandResult(0, "original preparation", "")

    monkeypatch.setattr(sandbox, "exec", execute)
    return sandbox, calls, state, receipts


def receipt(directory: Path) -> dict[str, Any]:
    files = list(directory.glob("*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_bytes())


def test_missing_declared_file_builds_once_and_records_original_data(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path], scm_project: bytes
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    sandbox.prepare("owned-container", [["original", "literal argument"]])
    result = receipt(receipts)
    assert calls.count(SOURCE_WHEEL_COMMAND) == 1
    assert calls[0] == "original 'literal argument'"
    assert state["present"]
    assert result["complete"]
    assert result["source_wheel_built"]
    assert result["original_pyproject_sha256"] == hashlib.sha256(scm_project).hexdigest()
    assert base64.b64decode(result["original_pyproject_b64"]) == scm_project
    assert result["container"] == "owned-container"
    assert result["private_preparation_provenance_only"]


def test_existing_version_file_skips_build_and_is_not_replaced(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    state["present"] = True
    sandbox.prepare("owned-container", [])
    assert SOURCE_WHEEL_COMMAND not in calls
    assert receipt(receipts)["version_file_before"] == receipt(receipts)["version_file_after"]
    assert not receipt(receipts)["source_wheel_built"]


def test_non_scm_project_retains_original_preparation_without_package_build(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    state["project"] = b'[project]\nname="plain"'
    sandbox.prepare("owned-container", [])
    assert SOURCE_WHEEL_COMMAND not in calls
    assert receipt(receipts)["complete"]


@pytest.mark.parametrize("failure", ["query", "wheel"])
def test_read_or_build_failure_is_retained_without_permission_or_dependency_fallback(
    failure: str,
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    state["query_exit" if failure == "query" else "wheel_exit"] = 1
    with pytest.raises(RuntimeError, match="Pinned native preparation failed"):
        sandbox.prepare("owned-container", [])
    assert not receipt(receipts)["complete"]
    assert sum(command == SOURCE_WHEEL_COMMAND for command in calls) == (failure == "wheel")
    assert not any("chmod" in command or "pip install" in command for command in calls)


def test_same_container_preparation_cannot_be_replayed_or_overwrite_receipt(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, _state, receipts = bounded_sandbox
    sandbox.prepare("owned-container", [])
    before = next(receipts.glob("*.json")).read_bytes()
    n_calls = len(calls)
    with pytest.raises(ValueError, match="Never repeat native preparation"):
        sandbox.prepare("owned-container", [])
    assert len(calls) == n_calls
    assert next(receipts.glob("*.json")).read_bytes() == before


def test_legacy_preparation_does_not_query_or_build_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = NativeSandbox("unix:///unused", "declared-owner")
    calls = []

    def execute(*args: Any, **kwargs: Any) -> CommandResult:
        calls.append(args[1])
        return CommandResult(0, "", "")

    monkeypatch.setattr(sandbox, "exec", execute)
    sandbox.prepare("owned-container", [["original", "command"]])
    assert calls == ["original command"]


def test_new_profile_requires_private_provenance_directory() -> None:
    with pytest.raises(ValueError, match="requires a private receipt directory"):
        NativeSandbox("unix:///unused", "owner", preparation="bounded_native_v1")


def test_missing_pyproject_preserves_legacy_environment_without_guessing_a_backend(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    state["project_present"] = False
    sandbox.prepare("owned-container", [])
    assert calls == [pyproject_query_command()]
    assert receipt(receipts)["complete"]
    assert "original_pyproject_b64" not in receipt(receipts)


def test_successful_build_without_declared_output_refuses_instead_of_inventing_a_version(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    state["generate"] = False
    with pytest.raises(ValueError, match="Declared SCM version file was not generated"):
        sandbox.prepare("owned-container", [])
    assert calls.count(SOURCE_WHEEL_COMMAND) == 1
    assert not receipt(receipts)["complete"]


def test_local_backend_path_and_oversized_configuration_refuse(scm_project: bytes) -> None:
    local_backend = scm_project.replace(b"[build-system]", b'[build-system]\nbackend-path=["."]')
    with pytest.raises(ValueError, match="Unsupported SCM build backend"):
        source_build_plan(local_backend)
    with pytest.raises(ValueError, match="exceeds the preparation profile"):
        source_build_plan(b" " * 131073)


def test_worker_override_is_the_only_container_start_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = []
    base, tree = "a" * 40, "b" * 40

    def docker(*args: str, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured.append(list(args))
        return subprocess.CompletedProcess(args, 0, "declared-container", "")

    def execute(container: str, command: str) -> CommandResult:
        if "rev-parse" in command:
            return CommandResult(0, base + "\n1\n", "")
        if "cat-file" in command:
            return CommandResult(0, f"commit {base}\ntree {tree}\n", "")
        if "rev-list --objects" in command:
            return CommandResult(0, base + "\n" + tree + "\n", "")
        return CommandResult(0, "", "")

    for mode in ("legacy", "bounded_native_v1"):
        sandbox = NativeSandbox(
            "unix:///unused",
            "same-owner",
            preparation=preparation_profile(mode),
            preparation_directory=tmp_path / "receipts",
        )
        monkeypatch.setattr(sandbox, "docker", docker)
        monkeypatch.setattr(sandbox, "exec", execute)
        monkeypatch.setattr(sandbox, "_exec", lambda *args, **kwargs: CommandResult(0, "", ""))
        monkeypatch.setattr(sandbox, "copy_to", lambda *args, **kwargs: None)
        sandbox.start("fixed-image", Path("unused.tgz"), base, "same-fixture")
    assert "PYTEST_XDIST_AUTO_NUM_WORKERS=2" not in captured[0]
    location = captured[1].index("PYTEST_XDIST_AUTO_NUM_WORKERS=2")
    assert captured[1][location - 1] == "--env"
    assert captured[1][: location - 1] + captured[1][location + 1 :] == captured[0]


def test_build_cannot_silently_change_original_project_configuration(
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    state["change_configuration"] = True
    with pytest.raises(ValueError, match="Source build changed the original pyproject data"):
        sandbox.prepare("owned-container", [])
    assert not receipt(receipts)["complete"]
    assert calls.count(SOURCE_WHEEL_COMMAND) == 1


@pytest.fixture
def hatch_vcs_project() -> bytes:
    return (
        b'[build-system]\nbuild-backend="hatchling.build"\n'
        b'[tool.hatch]\nversion.source="vcs"\n'
        b'build.hooks.vcs.version-file="package/_version.py"\n'
    )


def test_new_profile_selects_declared_hatch_hook_and_preserves_old_profile(
    hatch_vcs_project: bytes, scm_project: bytes
) -> None:
    assert source_build_plan(hatch_vcs_project) is None
    assert source_build_plan(hatch_vcs_project, profile="bounded_native_v2") == SourceBuildPlan(
        "package/_version.py", "hatchling.build"
    )
    assert source_build_plan(scm_project, profile="bounded_native_v2") == source_build_plan(
        scm_project
    )


@pytest.mark.parametrize(
    "path", ["../version.py", "/tmp/version.py", "tests/_version.py", "package/test_v.py", 3]
)
def test_hatch_generated_file_uses_same_safe_production_path_contract(
    hatch_vcs_project: bytes, path: object
) -> None:
    original = hatch_vcs_project.replace(b'"package/_version.py"', json.dumps(path).encode())
    with pytest.raises(ValueError, match="Unsupported SCM version-file path"):
        source_build_plan(original, profile="bounded_native_v2")


@pytest.mark.parametrize(
    "change",
    [
        b'[tool.hatch]\nversion.source="vcs"',
        b'[tool.hatch]\nversion.source="code"\nbuild.hooks.vcs.version-file="package/v.py"',
        b'[tool.hatch]\nversion.path="package/version.py"',
    ],
)
def test_no_generic_build_without_explicit_hatch_vcs_generation(change: bytes) -> None:
    assert source_build_plan(change, profile="bounded_native_v2") is None


@pytest.mark.parametrize(
    "original",
    [
        b'[build-system]\nbuild-backend="custom"\n[tool.hatch]\nversion.source="vcs"\nbuild.hooks.vcs.version-file="package/v.py"',
        b'[build-system]\nbuild-backend="hatchling.build"\nbackend-path=["."]\n[tool.hatch]\nversion.source="vcs"\nbuild.hooks.vcs.version-file="package/v.py"',
        b"[tool]\nhatch=[]",
        b'[tool.hatch]\nversion="vcs"',
        b'[tool.hatch]\nversion.source="vcs"\nbuild=[]',
        b'[tool.hatch]\nversion.source="vcs"\nbuild.hooks=[]',
        b'[tool.hatch]\nversion.source="vcs"\nbuild.hooks.vcs=[]',
    ],
)
def test_unsupported_hatch_configuration_refuses(original: bytes) -> None:
    with pytest.raises(ValueError, match="Unsupported Hatch"):
        source_build_plan(original, profile="bounded_native_v2")


def test_hatch_build_uses_existing_offline_command_and_records_original_backend(
    hatch_vcs_project: bytes,
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    sandbox.preparation_profile = "bounded_native_v2"
    state["project"] = hatch_vcs_project
    sandbox.prepare("owned-hatch-container", [])
    record = receipt(receipts)
    assert calls.count(SOURCE_WHEEL_COMMAND) == 1
    assert record["declared_build_backend"] == "hatchling.build"
    assert base64.b64decode(record["original_pyproject_b64"]) == hatch_vcs_project
    assert record["complete"]


def test_existing_hatch_output_is_never_overwritten(
    hatch_vcs_project: bytes,
    bounded_sandbox: tuple[NativeSandbox, list[str], dict[str, Any], Path],
) -> None:
    sandbox, calls, state, receipts = bounded_sandbox
    sandbox.preparation_profile = "bounded_native_v2"
    state.update(project=hatch_vcs_project, present=True)
    sandbox.prepare("owned-hatch-container", [])
    assert SOURCE_WHEEL_COMMAND not in calls
    assert receipt(receipts)["version_file_before"] == receipt(receipts)["version_file_after"]
