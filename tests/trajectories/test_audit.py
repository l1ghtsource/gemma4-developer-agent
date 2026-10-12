import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.data_pipeline.junit import parse_junit
from gemma4_agent.trajectories.audit import (
    check_provider_lineage,
    check_replay_lineage,
    check_verification_lineage,
)
from gemma4_agent.trajectories.budgets import gemma_messages
from gemma4_agent.trajectories.contracts import CompactPlan, digest, write_json
from gemma4_agent.trajectories.sandbox import execute_plan


@pytest.fixture
def replay() -> dict[str, Any]:
    task = {
        "instance_id": "owner__repo-1",
        "repo": "owner/repo",
        "base_commit": "base",
        "problem_statement": "Fix the real entry point.",
    }
    tools = [{"function": {"name": "submit_patch"}}]
    plan = CompactPlan.model_validate(
        {
            "steps": [
                {"analysis": "Submit the correction.", "tool_name": "submit_patch", "arguments": {}}
            ],
            "final": "Fixed the entry point.",
        }
    )
    result = {"status": "ok", "patch": "actual correction"}
    ledger = [
        {
            "tool": "submit_patch",
            "arguments": {},
            "positional": [],
            "result": result,
            "origin": "executed_in_fresh_native_container",
        }
    ]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "Task: " + task["problem_statement"]},
    ]
    observations, _ = execute_plan(plan.steps, {"submit_patch": lambda: result}, messages)
    messages.append({"role": "assistant", "content": plan.final})
    return {
        "record": {**task, "tools": tools, "messages": gemma_messages(messages)},
        "task": task,
        "policy": "policy",
        "tools": tools,
        "plan": plan,
        "ledger": ledger,
        "observations": observations,
    }


def test_audit_binds_replayed_messages(replay: dict[str, Any]) -> None:
    check_replay_lineage(**replay)


@pytest.mark.parametrize(
    "corruption",
    ["identity", "policy", "issue", "tools", "action", "intention", "observation", "extra_turn"],
)
def test_audit_rejects_invented_sft_lineage(replay: dict[str, Any], corruption: str) -> None:
    record = deepcopy(replay["record"])
    replay["record"] = record
    if corruption == "identity":
        record["base_commit"] = "different base"
    elif corruption == "policy":
        record["messages"][0]["content"] = "different policy"
    elif corruption == "issue":
        record["messages"][1]["content"] = "A different task."
    elif corruption == "tools":
        record["tools"] = [{"function": {"name": "invented_tool"}}]
    elif corruption == "action":
        record["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"fake": True}
    elif corruption == "intention":
        record["messages"][2]["reasoning_content"] = "Unexecuted reasoning."
    elif corruption == "observation":
        record["messages"][3]["content"] = json.dumps({"status": "ok", "patch": "invented"})
    else:
        record["messages"].append({"role": "assistant", "content": "An invented turn."})
    with pytest.raises(ValueError, match=r"identity|policy|issue|declarations|messages"):
        check_replay_lineage(**replay)


@pytest.mark.parametrize("corruption", ["arguments", "tool", "result", "origin", "missing"])
def test_audit_rejects_unexecuted_plan(replay: dict[str, Any], corruption: str) -> None:
    if corruption == "missing":
        replay["ledger"] = []
    else:
        replay["ledger"] = deepcopy(replay["ledger"])
        replay["ledger"][0][corruption] = "changed"
    with pytest.raises(ValueError, match=r"observation|ledger"):
        check_replay_lineage(**replay)


@pytest.fixture(params=["file", "source"])
def guarded_replay(replay, request):
    source = request.param == "source"
    arguments = (
        {"filepath": "source.py", "old_string": "unseen", "new_string": "replacement"}
        if source
        else {"filepath": "tests/test_existing.py", "content": "changed"}
    )
    tool = "edit_file" if source else "write_file"
    result = {
        "status": "error",
        "error_type": "SourceNotObserved" if source else "FileWriteProtected",
    }
    plan = CompactPlan.model_validate(
        {"steps": [{"tool_name": tool, "arguments": arguments}], "final": ""}
    )
    messages = replay["record"]["messages"][:2]
    observations, _ = execute_plan(
        plan.steps,
        {tool: lambda **kwargs: result},
        messages,
        expected_errors={0: result["error_type"]},
    )
    replay.update(
        plan=plan,
        observations=observations,
        ledger=[
            {
                "tool": tool,
                "arguments": arguments,
                "positional": [],
                "result": result,
                "origin": "public_source_edit_guard" if source else "public_file_write_guard",
            }
        ],
        guarded_file_tools=True,
        guarded_source_edits=source,
    )
    replay["record"]["messages"] = gemma_messages(messages)
    return replay


def test_audit_accepts_actual_declared_guard_denials(guarded_replay):
    check_replay_lineage(**guarded_replay)


@pytest.mark.parametrize(
    "corruption",
    ["undeclared", "wrong_path", "wrong_origin", "fake_success", "wrong_error", "wrong_tool"],
)
def test_audit_rejects_forged_or_undeclared_guard_origins(guarded_replay, corruption):
    data = deepcopy(guarded_replay)
    row = data["ledger"][0]
    if corruption == "undeclared":
        data["guarded_file_tools"] = data["guarded_source_edits"] = False
    elif corruption == "wrong_path":
        row["arguments"]["filepath"] = (
            "tests/test_existing.py" if data["guarded_source_edits"] else "source.py"
        )
    elif corruption == "wrong_origin":
        row["origin"] = "invented_guard"
    elif corruption == "fake_success":
        row["result"]["status"] = "ok"
    elif corruption == "wrong_error":
        row["result"]["error_type"] = "different"
    else:
        row["tool"] = "read_file"
    with pytest.raises(ValueError, match=r"guard|ledger"):
        check_replay_lineage(**data)


@pytest.fixture
def native_verification(tmp_path: Path) -> tuple[Path, Path, Path]:
    evidence = tmp_path / "evidence"
    directory = tmp_path / "verification"
    evidence.mkdir()
    directory.mkdir()
    patch = tmp_path / "patch.diff"
    patch.write_text("--- a/source.py\n+++ b/source.py\n@@ -1 +1 @@\n-answer = 0\n+answer = 42\n")
    for index in range(2):
        (directory / f"junit-{index}.xml").write_text(
            '<testsuite tests="2"><testcase file="tests.py" classname="suite" name="existing"/>'
            '<testcase file="tests.py" classname="suite" name="fixed"/></testsuite>'
        )
    tests = parse_junit(directory / "junit-0.xml")
    write_json(evidence / "candidate.json", {"test_paths": ["tests.py"]})
    write_json(
        evidence / "verification.json",
        {
            "required_f2p": ["tests.py::suite::fixed"],
            "required_p2p": ["tests.py::suite::existing"],
            "stages": [
                {"stage": "base", "tests": {"tests.py::suite::existing": "pass"}},
                {"stage": "gold", "tests": tests},
            ],
        },
    )
    write_json(
        directory / "result.json",
        {
            "passed": True,
            "patch_sha256": digest(patch),
            "repeats": [{"passed": True, "reasons": [], "tests": tests, "exit_code": 0}] * 2,
        },
    )
    return directory, patch, evidence


def test_audit_recomputes_native_verdict(native_verification: tuple[Path, Path, Path]) -> None:
    check_verification_lineage(*native_verification)


@pytest.mark.parametrize("corruption", ["patch", "failure", "missing", "skip", "repeat"])
def test_audit_distrusts_saved_pass_flags(
    native_verification: tuple[Path, Path, Path], corruption: str
) -> None:
    directory, patch, evidence = native_verification
    if corruption == "patch":
        patch.write_text(patch.read_text().replace("42", "43"))
    else:
        target = directory / "junit-1.xml"
        text = target.read_text()
        if corruption == "failure":
            text = text.replace('name="fixed"/>', 'name="fixed"><failure/></testcase>')
        elif corruption == "missing":
            text = text.replace('name="fixed"', 'name="different"')
        elif corruption == "skip":
            text = text.replace('name="fixed"/>', 'name="fixed"><skipped/></testcase>')
        else:
            text = text.replace('tests="2"', 'tests="3"').replace(
                "</testsuite>", '<testcase name="extra"/></testsuite>'
            )
        target.write_text(text)
        verdict = json.loads((directory / "result.json").read_text())
        verdict["repeats"][1]["tests"] = parse_junit(target)
        write_json(directory / "result.json", verdict)
    with pytest.raises(ValueError, match=r"patch|acceptance|repeats"):
        check_verification_lineage(directory, patch, evidence)


@pytest.fixture
def provider_journal(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    request = {"model": "teacher", "messages": [{"role": "user", "content": "original issue"}]}
    usage = {"prompt_tokens": 20, "completion_tokens": 10}
    with gzip.open(tmp_path / "requests.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"index": 0, "request": request}) + "\n")
    with gzip.open(tmp_path / "provider.jsonl.gz", "wt") as stream:
        stream.write(
            json.dumps(
                {
                    "index": 0,
                    "request": request,
                    "status_code": 200,
                    "response": {"usage": usage},
                    "wall_s": 2,
                }
            )
            + "\n"
        )
    return tmp_path, {
        "n_calls": 1,
        "n_requests": 1,
        "unfinished_requests": 0,
        "calls": [{"index": 0, "wall_s": 2, "usage": usage}],
        "usage_complete": True,
    }


def test_audit_recomputes_provider_usage(provider_journal: tuple[Path, dict[str, Any]]) -> None:
    check_provider_lineage(*provider_journal)


@pytest.mark.parametrize("corruption", ["cost", "pending", "count", "different_request"])
def test_audit_rejects_unproven_provider_summary(
    provider_journal: tuple[Path, dict[str, Any]], corruption: str
) -> None:
    directory, summary = provider_journal
    if corruption == "cost":
        summary["calls"][0]["usage"]["completion_tokens"] = 1
    elif corruption == "pending":
        summary["unfinished_requests"] = 1
    elif corruption == "count":
        summary["n_requests"] = 2
    else:
        with gzip.open(directory / "requests.jsonl.gz", "wt") as stream:
            stream.write(json.dumps({"index": 0, "request": {"messages": ["different"]}}) + "\n")
    with pytest.raises(ValueError, match="journals"):
        check_provider_lineage(directory, summary)
