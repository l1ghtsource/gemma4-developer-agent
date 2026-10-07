from pathlib import Path
from types import SimpleNamespace

import pytest

from gemma4_agent.harnesses.native_agentless import LocalTaskDataset, junit_states
from gemma4_agent.harnesses.native_campaign import freeze_source
from gemma4_agent.harnesses.native_sandbox import solver_input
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


def test_native_solver_input_excludes_evaluator_secrets(tmp_path: Path) -> None:
    task = SimpleNamespace(
        instance_id="example",
        problem_statement="Public issue",
        patch="SECRET_FIX",
        test_patch="SECRET_TEST",
        FAIL_TO_PASS=["SECRET_ID"],
        hints_text="SECRET_HINT",
    )
    plan = {
        "method": "mini-swe-agent",
        "native_connector": {"upstream_config": "config.yaml", "model_name": "local"},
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
        return b"tools/submit\0LICENSE\0"

    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_campaign.subprocess.check_output", git_output
    )
    target = tmp_path / "frozen"
    freeze_source(source, target)
    assert (target / "tools/submit").read_bytes() == tool.read_bytes()
    assert (target / "tools/submit").stat().st_mode & 0o111 == 0o111
    assert (target / "LICENSE").read_bytes() == (source / "LICENSE").read_bytes()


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
