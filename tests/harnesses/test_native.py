import hashlib
import json
import subprocess
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from gemma4_agent.harnesses import native_campaign
from gemma4_agent.harnesses.native_agentless import (
    LocalTaskDataset,
    invoke_native_stage,
    junit_states,
    passing_baseline_tests,
)
from gemma4_agent.harnesses.native_campaign import freeze_source
from gemma4_agent.harnesses.native_sandbox import solver_input
from gemma4_agent.harnesses.native_transport import NativeTransportError
from scripts.runtime.research_state import tree_digest


def test_local_dataset_preserves_native_row_selection_and_column_access() -> None:
    rows = [
        {"instance_id": "one", "problem_statement": "First issue"},
        {"instance_id": "two", "problem_statement": "Second issue"},
    ]
    dataset = LocalTaskDataset(rows)
    assert len(dataset) == 2
    assert dataset["instance_id"] == ["one", "two"]
    assert [row for row in dataset if row["instance_id"] == "two"] == [rows[1]]
    assert dataset[0] == rows[0]


def test_visible_junit_keeps_failures_skips_and_parameterized_nodeids() -> None:
    xml = """<testsuites><testsuite>
    <testcase classname="tests.test_client" name="test_get[value.1]" />
    <testcase classname="tests.test_client.TestClient" name="test_post"><failure/></testcase>
    <testcase classname="tests.test_client" name="test_skip"><skipped/></testcase>
    <testcase classname="tests.test_client" name="test_error"><error/></testcase>
    </testsuite></testsuites>"""
    assert junit_states(xml) == {
        "tests/test_client.py::test_get[value.1]": True,
        "tests/test_client.py::TestClient::test_post": False,
        "tests/test_client.py::test_skip": False,
        "tests/test_client.py::test_error": False,
    }
    assert junit_states(None) == {}


@pytest.mark.parametrize("returncode", [2, 3, 4, 5, -1])
def test_visible_baseline_rejects_failed_collection_even_with_junit(returncode: int) -> None:
    xml = '<testsuite><testcase classname="tests.test_client" name="test_get" /></testsuite>'
    with pytest.raises(NativeTransportError, match="complete collection"):
        passing_baseline_tests({"returncode": returncode, "junit": xml})


@pytest.mark.parametrize(
    "xml",
    [
        None,
        "<testsuite/>",
        '<testsuite><testcase classname="tests.client" name="test_get"><error/></testcase></testsuite>',
    ],
)
def test_visible_baseline_cannot_disable_regression_on_empty_results(xml: str | None) -> None:
    with pytest.raises(NativeTransportError):
        passing_baseline_tests({"returncode": 0, "junit": xml})


def test_visible_baseline_retains_passing_nodes_when_real_tests_fail() -> None:
    xml = '<testsuite><testcase classname="tests.client" name="test_get"/><testcase classname="tests.client" name="test_post"><failure/></testcase></testsuite>'
    assert passing_baseline_tests({"returncode": 1, "junit": xml}) == ["tests/client.py::test_get"]


def test_regression_entry_point_preserves_adapted_context_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = ModuleType("agentless.test.select_regression_tests")
    exec(
        "MAX_CONTEXT_LENGTH = 128000\n"
        "def main():\n"
        "    global observed_limit\n"
        "    observed_limit = MAX_CONTEXT_LENGTH\n",
        module.__dict__,
    )
    module.__dict__["MAX_CONTEXT_LENGTH"] = 32768 - 1024 - 256
    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_agentless.importlib.import_module", lambda name: module
    )
    invoke_native_stage(module.__name__)
    assert module.__dict__["observed_limit"] == 31488


@pytest.fixture
def native_probe_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    ids = ["fastapi_probe", "httpx_probe", "requests_probe", "rich_probe"]
    rows = []
    for instance in ids:
        directory = tmp_path / "logs" / instance
        directory.mkdir(parents=True)
        (directory / "trajectory.json").write_text("[]")
        (directory / "result.json").write_text(
            json.dumps(
                {
                    "native_recipe_complete": True,
                    "visible_regression_baseline": {"passing_tests": 10, "returncode": 1},
                    "native_classes": {},
                    "prompt_sha256": {},
                }
            )
        )
        rows.append(
            {
                "log_path": f"logs/{instance}/trajectory.json",
                "http_request_count": 1,
                "n_tool_calls": 1,
            }
        )
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "upstream": {"tree_sha256": "source"},
                "native_connector": {},
                "source_hashes": {},
            }
        )
    )

    def populate(run: Path, method: str, **kwargs: object) -> None:
        assert method == "agentless"
        assert kwargs["probe_ids"] is None
        (run / "splits").mkdir()
        (run / "splits/eval_ids.txt").write_text("\n".join(ids) + "\n")

    def observations(run: Path, actual_ids: list[str], *args: object, **kwargs: object) -> list:
        assert actual_ids == ids
        return rows

    monkeypatch.setattr(native_campaign, "create_diagnostic", lambda kind: tmp_path)
    monkeypatch.setattr(native_campaign, "populate_native", populate)
    monkeypatch.setattr(native_campaign, "execute_native", lambda *args, **kwargs: None)
    monkeypatch.setattr(native_campaign, "observations", observations)
    return tmp_path


def test_native_probe_uses_frozen_effective_ids(native_probe_fixture: Path) -> None:
    native_campaign.native_probe("agentless", port=1, audit_port=2)
    proof = json.loads((native_probe_fixture / "proof.json").read_text())
    assert len(proof["task_ids"]) == 4
    assert proof["http_request_count"] == 4


@pytest.mark.parametrize(
    "change",
    [
        {"native_recipe_complete": False},
        {"visible_regression_baseline": {"passing_tests": 0, "returncode": 0}},
        {"visible_regression_baseline": {"passing_tests": 10, "returncode": 2}},
    ],
)
def test_agentless_gate_checks_every_repository_probe(
    native_probe_fixture: Path, change: dict[str, object]
) -> None:
    path = native_probe_fixture / "logs/rich_probe/result.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError, match="every probe task"):
        native_campaign.native_probe("agentless", port=1, audit_port=2)
    assert not (native_probe_fixture / "proof.json").exists()


@pytest.mark.parametrize("effective_output", [4096, 1024])
def test_agentless_context_gate_checks_effective_output_and_allows_native_http_retries(
    native_probe_fixture: Path, effective_output: int
) -> None:
    payload = {
        "model": str(native_campaign.MODEL),
        "messages": [{"role": "user", "content": "Original issue and code"}],
        "max_tokens": effective_output,
        "temperature": 0.8,
        "n": 9,
    }
    event = {
        "stage": "agentless.repair.repair",
        "native_output_tokens": 1024,
        "request_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
    }
    logs = native_probe_fixture / "logs"
    (logs / "http_requests.jsonl").write_text((json.dumps({"request": payload}) + "\n") * 2)
    for path in logs.glob("*/result.json"):
        measured = json.loads(path.read_text())
        measured["agentless_context_stats"] = {
            "queries": 1,
            "max_reserved_context_tokens": 5000,
        }
        path.write_text(json.dumps(measured))
        (path.parent / "context_events.jsonl").write_text(json.dumps(event) + "\n")
    if effective_output == 4096:
        native_campaign.native_probe(
            "agentless", port=1, audit_port=2, policy="agentless-context-v1"
        )
        assert (native_probe_fixture / "proof.json").exists()
    else:
        with pytest.raises(ValueError, match="allowance did not reach HTTP"):
            native_campaign.native_probe(
                "agentless", port=1, audit_port=2, policy="agentless-context-v1"
            )
        assert not (native_probe_fixture / "proof.json").exists()


@pytest.mark.parametrize("method", ["mini-swe-agent", "openhands", "opencode"])
def test_native_solver_input_excludes_evaluator_secrets(tmp_path: Path, method: str) -> None:
    task = SimpleNamespace(
        instance_id="example",
        problem_statement="Public issue",
        patch="SECRET_FIX",
        test_patch="SECRET_TEST",
        FAIL_TO_PASS=["SECRET_ID"],
        hints_text="SECRET_HINT",
        repo="local/example",
    )
    plan = {
        "method": method,
        "native_connector": {
            "upstream_config": "config.yaml",
            "model_name": "local",
            "openhands_sources": {"benchmark": "a", "sdk": "b", "extensions": "c"},
        },
    }
    request = solver_input(task, plan, tmp_path, "container", "image", "endpoint")
    assert request["problem_statement"] == "Public issue"
    assert not any("SECRET" in str(value) for value in request.values())
    assert not {"patch", "test_patch", "FAIL_TO_PASS", "hints_text"}.intersection(request)


def test_freeze_preserves_complete_tool_tree_and_executable_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "upstream"
    (source / "tools").mkdir(parents=True)
    tool = source / "tools/submit"
    tool.write_text("#!/bin/sh\ntrue\n")
    tool.chmod(0o755)
    (source / "LICENSE").write_text("License fixture")

    def git_output(args: list[str], **kwargs: object) -> str | bytes:
        if "rev-parse" in args:
            return "a" * 40 + "\n"
        if "status" in args:
            return ""
        return (
            b"100755 "
            + b"a" * 40
            + b" 0\ttools/submit\0"
            + b"100644 "
            + b"b" * 40
            + b" 0\tLICENSE\0"
        )

    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_campaign.subprocess.check_output", git_output
    )
    target = tmp_path / "frozen"
    freeze_source(source, target)
    assert (target / "tools/submit").read_bytes() == tool.read_bytes()
    assert (target / "tools/submit").stat().st_mode & 0o111 == 0o111
    assert (target / "LICENSE").read_bytes() == (source / "LICENSE").read_bytes()


def test_freeze_includes_pinned_submodule_tools_and_rejects_dirty_dependencies(
    tmp_path: Path,
) -> None:
    def git(repository: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repository), *args],
            check=True,
            capture_output=True,
        )

    backend = tmp_path / "backend"
    backend.mkdir()
    git(backend, "init")
    (backend / "agent.py").write_text("ORIGINAL_POLICY = True\n")
    git(backend, "add", "agent.py")
    git(
        backend,
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "backend",
    )
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init")
    git(source, "-c", "protocol.file.allow=always", "submodule", "add", str(backend), "vendor/sdk")
    git(
        source,
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "source",
    )
    frozen = tmp_path / "frozen"
    freeze_source(source, frozen)
    assert (frozen / "vendor/sdk/agent.py").read_bytes() == (backend / "agent.py").read_bytes()
    (source / "vendor/sdk/agent.py").write_text("ORIGINAL_POLICY = False\n")
    with pytest.raises(ValueError, match="clean"):
        freeze_source(source, tmp_path / "dirty")


def test_native_symlink_hash_tracks_target_and_rejects_escape(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "one").write_text("same")
    (source / "two").write_text("same")
    link = source / "link"
    link.symlink_to("one")
    first = tree_digest(source, allow_internal_symlinks=True)
    link.unlink()
    link.symlink_to("two")
    assert tree_digest(source, allow_internal_symlinks=True) != first
    link.unlink()
    link.symlink_to("../private")
    with pytest.raises(ValueError, match="symlinks"):
        tree_digest(source, allow_internal_symlinks=True)
