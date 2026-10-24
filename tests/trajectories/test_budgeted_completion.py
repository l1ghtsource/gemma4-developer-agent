import asyncio
import gzip
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories import natural
from gemma4_agent.trajectories.budgeted_completion import (
    completion_phase,
    focused_pytest,
    public_completion_state,
)
from gemma4_agent.trajectories.budgeted_generation_audit import audit_budgeted_generation
from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits
from gemma4_agent.trajectories.natural import NaturalSettings, public_prefix
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture


def pair(
    name: str, arguments: dict[str, Any], result: dict[str, Any], index: int
) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": str(index),
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        },
        {"role": "tool", "name": name, "tool_call_id": str(index), "content": json.dumps(result)},
    ]


@pytest.fixture
def checked() -> list[dict[str, Any]]:
    return [
        *pair(
            "edit_file",
            {"filepath": "module.py", "old_string": "a", "new_string": "b"},
            {"status": "ok"},
            0,
        ),
        *pair(
            "run_command",
            {"command": "python -m pytest tests/test_module.py -q"},
            {"status": "ok", "exit_code": 0, "stdout": "2 passed in 0.1s"},
            1,
        ),
    ]


@pytest.mark.parametrize(
    "command",
    [
        "pytest tests/test_one.py -q",
        "python3 -m pytest tests",
        "uv run pytest tests/test_one.py",
        "/venv/bin/python3.12 -m pytest test_one.py::test_a",
    ],
)
def test_only_direct_test_commands_can_schedule_closure(command: str) -> None:
    assert focused_pytest(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo pytest tests",
        "python -c 'print(\"pytest tests\")'",
        "pytest tests | tail -15; echo EXIT=$?",
        "pytest tests && echo ok",
        "pytest tests --collect-only",
        "pytest tests --setup-only",
        "pytest tests\ntrue",
        "pytest",
        "pytest --version tests",
        "pytest -k tests",
        "pytest --rootdir tests",
        "echo $(pytest tests)",
        "python -m unittest tests",
        "pytest 'tests",
    ],
)
def test_prose_pipelines_collection_and_unsupported_runners_are_not_test_evidence(
    command: str,
) -> None:
    assert not focused_pytest(command)


@pytest.mark.parametrize(
    "mutation",
    [
        "test_before_edit",
        "no_passed_tests",
        "failed_test",
        "string_exit",
        "changed_again",
        "unknown_shell_after_test",
        "protected_edit",
        "mismatched_call",
    ],
)
def test_closure_readiness_requires_fresh_bound_public_edit_and_test(
    checked: list[dict[str, Any]], mutation: str
) -> None:
    assert public_completion_state(checked) == (True, False)
    if mutation == "test_before_edit":
        checked = checked[2:] + checked[:2]
    elif mutation == "changed_again":
        checked += pair(
            "write_file", {"filepath": "other.py", "content": "new"}, {"status": "ok"}, 2
        )
    elif mutation == "unknown_shell_after_test":
        checked += pair(
            "run_command", {"command": "python change.py"}, {"status": "ok", "exit_code": 0}, 2
        )
    elif mutation == "protected_edit":
        checked[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {"filepath": "tests/test_a.py", "old_string": "a", "new_string": "b"}
        )
    elif mutation == "mismatched_call":
        checked[1]["tool_call_id"] = "another"
        with pytest.raises(ValueError, match="bound public"):
            public_completion_state(checked)
        return
    else:
        result = json.loads(checked[3]["content"])
        if mutation == "no_passed_tests":
            result["stdout"] = "2 collected"
        elif mutation == "failed_test":
            result["exit_code"] = 1
        else:
            result["exit_code"] = "0"
        checked[3]["content"] = json.dumps(result)
    assert public_completion_state(checked) == (False, False)


def test_reserves_are_inside_original_budget_and_require_a_real_submit(
    checked: list[dict[str, Any]],
) -> None:
    assert completion_phase([], 8192, 4096, 60).max_tokens == 4096
    assert completion_phase([], 2000, 4096, 60).max_tokens == 464
    assert completion_phase(checked, 3072, 4096, 60).name == "submit"
    assert completion_phase(checked, 3073, 4096, 60).name == "explore"
    assert completion_phase(checked, 2000, 4096, 60).max_tokens == 512
    with pytest.raises(ValueError, match="reserve exhausted"):
        completion_phase([], 1536, 4096, 60)
    checked += pair("submit_patch", {}, {"status": "ok", "patch_size": 50}, 2)
    phase = completion_phase(checked, 1488, 4096, 60)
    assert (phase.name, phase.max_tokens) == ("final", 1024)


def test_last_two_turns_reserve_model_submission_and_final(checked: list[dict[str, Any]]) -> None:
    history = [{"role": "assistant", "content": "synthetic earlier turn"}] * 56 + checked
    assert completion_phase(history, 7000, 4096, 60).name == "submit"
    with pytest.raises(ValueError, match="without public edit/test"):
        completion_phase(history[:-4] + [{"role": "assistant", "content": "x"}] * 2, 7000, 4096, 60)


@pytest.mark.parametrize(
    "update",
    [
        {"teaching_mode": "reference_solution"},
        {"response_candidates": 2},
        {"response_tokens": 2048},
        {"factual_response_selection": True},
    ],
)
def test_budgeted_profile_cannot_silently_enable_other_generation_modes(
    update: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match=r"Budgeted|Guided"):
        NaturalSettings.model_validate(
            {"completion_control": "budgeted_blind_v1", "response_tokens": 4096, **update}
        )


@pytest.fixture
def route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    s = SimpleNamespace(
        directory=tmp_path / "new-source",
        requests=[],
        executed=[],
        stopped=0,
        contexts=0,
        failure=None,
        patch="diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-a\n+b\n",
        task={
            "instance_id": "synthetic",
            "repo": "toy/repo",
            "base_commit": "a" * 40,
            "problem_statement": "Return the expected value.",
        },
        policy="Synthetic public policy, no private reference.",
        settings=NaturalSettings(completion_control="budgeted_blind_v1", response_tokens=4096),
        config=CollectionConfig(
            model="deepseek-synthetic",
            docker_host="unused",
            gemma_tokenizer="unused",
            teacher_protocol="deepseek_vllm",
            student=StudentLimits(tool_calls=60),
        ),
    )
    s.tools = [
        {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
        for name in ["read_file", "edit_file", "run_command", "submit_patch"]
    ]
    s.ctx = SimpleNamespace(patch_submitted=False, submitted_patch=None)

    def stop() -> None:
        s.stopped += 1

    s.ctx.stop_agent_session = stop

    def context(*_: Any, **kwargs: Any) -> Any:
        s.contexts += 1
        return s.ctx

    def instrument(ctx: Any, directory: Path, **kwargs: Any) -> dict[str, Any]:
        def execute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            s.executed.append(name)
            if name == "submit_patch":
                ctx.patch_submitted, ctx.submitted_patch = True, s.patch
            result = {"status": "ok", "exit_code": 0, "stdout": "2 passed in 0.1s", "content": "a"}
            with (directory / "tools.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {"tool": name, "arguments": arguments, "result": result, "wall_s": 0.01}
                    )
                    + "\n"
                )
            return result

        return {
            name: (lambda name=name, **arguments: execute(name, arguments))
            for name in [t["function"]["name"] for t in s.tools]
        }

    actions = [
        ("read_file", {"filepath": "module.py"}, 3000),
        ("edit_file", {"filepath": "module.py", "old_string": "a", "new_string": "b"}, 2000),
        ("run_command", {"command": "pytest tests/test_module.py -q"}, 400),
        ("submit_patch", {}, 100),
        (None, {}, 100),
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        index = len(s.requests)
        s.requests.append(json.loads(request.content))
        name, arguments, used = actions[index]
        if (index == 3 and s.failure == "unknown") or (index == 0 and s.failure == "unknown_first"):
            raise httpx.ReadTimeout("Synthetic unanswered request", request=request)
        if index == 3 and s.failure == "wrong_tool":
            name, arguments = "read_file", {"filepath": "module.py"}
        if index == 3 and s.failure == "wrong_arguments":
            arguments = {"invented": True}
        if index == 3 and s.failure == "overrun":
            used = 513
        message: dict[str, Any] = {
            "content": "" if name else "The displayed focused tests passed.",
            "reasoning_content": "Original synthetic native reasoning\r\n" * 3,
        }
        if s.failure == "zero_reasoning":
            message.pop("reasoning_content")
        if name:
            message["tool_calls"] = [
                {
                    "id": f"actual-{index}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        if index == 4 and s.failure == "empty_final":
            message["content"] = None
        return httpx.Response(
            500 if index == 3 and s.failure == "non_success" else 200,
            json={
                "id": f"response-{index}",
                "choices": [
                    {
                        "finish_reason": "length"
                        if s.failure == "truncated" and index == 3
                        else "stop",
                        "message": message,
                    }
                ],
                "usage": None
                if index == 3 and s.failure == "uncosted"
                else {
                    "prompt_tokens": 100,
                    "completion_tokens": used,
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            },
        )

    class Tokenizer:
        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [0] * len(text)

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> list[int]:
            return [0] * len(json.dumps(messages))

    s.tokenizer = Tokenizer()
    s.sandbox = SimpleNamespace(exec=lambda *a: SimpleNamespace(exit_code=0, stdout=s.patch))
    monkeypatch.setattr(natural, "context", context)
    monkeypatch.setattr(natural, "instrument_tools", instrument)
    monkeypatch.setattr(natural, "public_tool_declarations", lambda _: deepcopy(s.tools))
    monkeypatch.setattr(natural, "teacher_request_tokens", lambda *a: 100)
    monkeypatch.setattr(
        "gemma4_agent.trajectories.teacher_protocol.load_teacher_tokenizer", lambda _: s.tokenizer
    )
    monkeypatch.setattr(
        ProviderCapture,
        "client",
        lambda self: CapturedClient(self, transport=httpx.MockTransport(respond)),
    )
    return s


def run(s: SimpleNamespace) -> dict[str, Any]:
    return asyncio.run(
        natural.public_rollout(
            s.config,
            s.settings,
            s.sandbox,
            "mock-existing-context",
            s.task,
            s.policy,
            s.directory,
            s.tokenizer,
            source_completion_limit=8192,
        )
    )


def audit(s: SimpleNamespace, *, complete: bool) -> dict[str, Any]:
    return audit_budgeted_generation(
        s.directory,
        json.loads((s.directory / "messages.json").read_text()),
        s.tools,
        s.policy,
        s.task,
        s.settings,
        s.config,
        complete=complete,
    )


def test_mocked_route_keeps_one_context_original_pairs_and_reserved_submit_final(
    route: SimpleNamespace,
) -> None:
    s = route
    summary = run(s)
    assert summary["error"] is None
    assert s.contexts == s.stopped == 1
    assert s.executed == ["read_file", "edit_file", "run_command", "submit_patch"]
    assert [r["max_tokens"] for r in s.requests] == [4096, 3656, 1656, 512, 1024]
    assert s.requests[3]["tool_choice"] == {
        "type": "function",
        "function": {"name": "submit_patch"},
    }
    assert s.requests[4]["tool_choice"] == "none"
    messages = json.loads((s.directory / "messages.json").read_text())
    assert messages[:2] == public_prefix(s.task, s.policy)
    assert all(r["messages"] == messages[: 2 + 2 * i] for i, r in enumerate(s.requests))
    assert all(
        m["reasoning_content"].endswith("\r\n") for m in messages if m["role"] == "assistant"
    )
    assert [r["phase"] for r in audit(s, complete=True)["calls"]] == [
        "explore",
        "explore",
        "explore",
        "submit",
        "final",
    ]
    natural.check_generation_lineage(
        s.directory,
        messages,
        s.tools,
        s.policy,
        s.task,
        s.settings,
        config=s.config,
        source_completion_limit=8192,
    )


@pytest.mark.parametrize(
    "failure",
    [
        "wrong_tool",
        "wrong_arguments",
        "empty_final",
        "unknown",
        "unknown_first",
        "uncosted",
        "non_success",
        "overrun",
        "truncated",
        "zero_reasoning",
    ],
)
def test_failed_route_has_no_repair_retry_or_synthetic_final(
    route: SimpleNamespace, failure: str
) -> None:
    s = route
    s.failure = failure
    summary = run(s)
    assert summary["error"]
    assert s.contexts == s.stopped == 1
    if failure in {
        "wrong_tool",
        "wrong_arguments",
        "unknown",
        "uncosted",
        "non_success",
        "overrun",
        "truncated",
    }:
        assert s.executed == ["read_file", "edit_file", "run_command"]
        assert len(s.requests) == 4
    if failure != "zero_reasoning":
        proof = audit(s, complete=False)
        assert proof["calls"][-1]["response_error"] or proof["calls"][-1]["cost_error"]
        assert not proof["calls"][-1]["retained"]
    if failure in {"unknown", "unknown_first", "uncosted"}:
        assert not summary["provider"]["usage_complete"]
        assert audit(s, complete=False)["calls"][-1]["cost_error"]
    assert not list(s.directory.rglob("sft.json"))


@pytest.mark.parametrize(
    "mutation",
    ["ceiling", "tool_choice", "native_rewrite", "sdk_result", "future_context", "response_order"],
)
def test_source_specific_audit_refuses_request_response_or_sdk_corruption(
    route: SimpleNamespace, mutation: str
) -> None:
    s = route
    assert run(s)["error"] is None
    path = s.directory / "provider.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if mutation == "ceiling":
        rows[3]["request"]["max_tokens"] = 8192
    elif mutation == "tool_choice":
        rows[3]["request"]["tool_choice"] = "auto"
    elif mutation == "native_rewrite":
        rows[0]["response"]["choices"][0]["message"]["reasoning_content"] = "Posthoc explanation"
    elif mutation == "future_context":
        rows[0]["request"]["messages"].append(
            {"role": "user", "content": "Future native test PASS"}
        )
    elif mutation == "response_order":
        rows[1], rows[2] = rows[2], rows[1]
    else:
        ledger = s.directory / "tools.jsonl"
        data = [json.loads(line) for line in ledger.read_text().splitlines()]
        data[0]["result"]["content"] = "Invented observation"
        ledger.write_text("\n".join(map(json.dumps, data)))
    with gzip.open(path, "wt") as stream:
        stream.write("\n".join(map(json.dumps, rows)))
    if mutation in {"ceiling", "tool_choice", "future_context"}:
        with gzip.open(s.directory / "requests.jsonl.gz", "wt") as stream:
            stream.write(
                "\n".join(
                    json.dumps({"index": i, "request": row["request"]})
                    for i, row in enumerate(rows)
                )
            )
    with pytest.raises(ValueError, match=r"differs|different|changed"):
        audit(s, complete=True)
