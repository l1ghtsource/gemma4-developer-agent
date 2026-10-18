import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories import codex_local_session as local
from gemma4_agent.trajectories.codex_demonstrations import demonstration_view


def action(name: str, identifier: str) -> bytes:
    return json.dumps(
        {
            "type": "action",
            "message": {
                "role": "assistant",
                "content": "I will inspect the original lookup before choosing its behavior.",
                "tool_calls": [
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": '{"filepath":"lookup.py"}'
                            if name == "read_file"
                            else "{}",
                        },
                    }
                ],
            },
        }
    ).encode()


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    task = tmp_path / "public-task.json"
    task.write_text(
        json.dumps(
            {
                "instance_id": "mock-task",
                "repo": "mock/repo",
                "base_commit": "a" * 40,
                "problem_statement": "Fix the absent-entry lookup.",
            }
        )
    )
    snapshot = tmp_path / "base.tgz"
    snapshot.write_bytes(b"SYNTHETIC snapshot; no task/program execution")
    policy = tmp_path / "policy.md"
    policy.write_text("Original synthetic public policy.")
    state = SimpleNamespace(
        native_started=0,
        native_stopped=0,
        context_stopped=0,
        budget_failure=False,
        context_failure=False,
        responses=[],
        encoding_called=0,
    )

    class FakeSandbox:
        def __init__(self, docker_host: str, owner: str, *, extraction_profile: str) -> None:
            assert extraction_profile == "preserve_safe_original_symlinks_v1"
            state.owner = owner

        def start(self, image: str, archive: Path, base: str, identity: str) -> str:
            state.native_started += 1
            state.start_args = (image, archive, base, identity)
            return "mock-owned-container"

        def stop(self, container: str) -> None:
            assert container == "mock-owned-container"
            state.native_stopped += 1

        def docker(self, *args: str, **kwargs: Any) -> SimpleNamespace:
            assert "label=gemma4.teacher.owner=" + state.owner in args
            return SimpleNamespace(returncode=0, stdout="")

    ctx = SimpleNamespace(patch_submitted=False, submitted_patch=None)

    def stop_context() -> None:
        state.context_stopped += 1

    ctx.stop_agent_session = stop_context

    def make_context(
        config: Any,
        sandbox: Any,
        container: str,
        public: dict[str, Any],
        directory: Path,
        *,
        teacher: bool,
    ) -> Any:
        assert teacher is True
        assert set(public) == local.PUBLIC_TASK_KEYS
        assert config.student.generated_tokens == 8192
        assert config.student.context_tokens == 32768
        assert config.student.tool_calls == config.student.turns == 60
        assert config.teacher_command_seconds == 60
        if state.context_failure:
            raise RuntimeError("Mocked SDK context initialization failure")
        return ctx

    def instrument(context: Any, directory: Path, **guards: Any) -> dict[str, Any]:
        assert all(guards.values())

        def append(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
            with (directory / "tools.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "tool": name,
                            "arguments": arguments,
                            "positional": [],
                            "result": result,
                            "wall_s": 0.1,
                        }
                    )
                    + "\n"
                )
            return result

        def read_file(filepath: str) -> dict[str, str]:
            return append(
                "read_file", {"filepath": filepath}, {"content": "SYNTHETIC SDK observation"}
            )

        def submit_patch() -> dict[str, str]:
            ctx.patch_submitted = True
            ctx.submitted_patch = "SYNTHETIC exact submitted diff\r\n"
            return append("submit_patch", {}, {"status": "submitted"})

        return {"read_file": read_file, "submit_patch": submit_patch}

    def declarations(functions: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {"filepath": {"type": "string"}}
                        if name == "read_file"
                        else {},
                        "required": ["filepath"] if name == "read_file" else [],
                    },
                },
            }
            for name in functions
        ]

    class FakeServer:
        def __init__(self, bridge: Any, socket: Path) -> None:
            self.bridge = bridge
            self.socket = socket

        def serve_forever(self, stop: Any, *, stop_on_terminal: bool) -> None:
            assert stop_on_terminal is True
            ready = json.loads((Path(state.arguments["output"]) / "ready.json").read_bytes())
            assert ready["socket"] == str(self.socket)
            first = self.bridge.handle(action("read_file", "read-1"))
            state.responses.append(first)
            if first["status"] == "blocked":
                return
            state.responses.append(self.bridge.handle(action("submit_patch", "submit-1")))
            state.responses.append(
                self.bridge.handle(
                    json.dumps(
                        {
                            "type": "final",
                            "message": {"role": "assistant", "content": "Updated the lookup."},
                        }
                    ).encode()
                )
            )

        def close(self) -> None:
            state.socket_closed = True

    def budget(
        tokenizer: Any, messages: Any, tools: Any, limits: Any, seconds: float
    ) -> dict[str, Any]:
        assert seconds in [0.1, 0.2]
        assert messages[2]["content"] == ""
        assert messages[2]["reasoning_content"]
        return {
            "passed": not state.budget_failure,
            "errors": ["generated_tokens: 9000 > 8192"] if state.budget_failure else [],
            "tool_wall_s": seconds,
            "real_l4_qualified": False,
        }

    def encoding(
        journal: Any, tokenizer: Any, limits: Any, seconds: float, **binding: Any
    ) -> dict[str, Any]:
        state.encoding_called += 1
        assert demonstration_view(journal).finished
        assert seconds == 0.2
        return {
            "technical_passed": True,
            "native_reasoning_quota_satisfied": False,
            "accepted": False,
            "training_qualified": False,
            "mock_only": True,
        }

    monkeypatch.setattr(local, "NativeSandbox", FakeSandbox)
    monkeypatch.setattr(local, "context", make_context)
    monkeypatch.setattr(local, "instrument_tools", instrument)
    monkeypatch.setattr(local, "public_tool_declarations", declarations)
    monkeypatch.setattr(
        local, "load_sdk_namespaces", lambda root: {"scope": "MOCK SDK package routes"}
    )
    monkeypatch.setattr(
        local, "_load_tokenizer", lambda path: (object(), dict(local.GEMMA_ASSET_SHA256))
    )
    monkeypatch.setattr(local, "CodexBridgeServer", FakeServer)
    monkeypatch.setattr(local, "check_limits", budget)
    monkeypatch.setattr(local, "prepare_observable_encoding_review", encoding)
    state.arguments = {
        "public_task_path": task,
        "task_packet_sha256": hashlib.sha256(task.read_bytes()).hexdigest(),
        "image_id": "sha256:" + "b" * 64,
        "snapshot": snapshot,
        "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "base_commit": "a" * 40,
        "owner": "mock-owner",
        "output": tmp_path / "new-session",
        "docker_host": "unix:///mock-do-not-execute.sock",
        "public_policy_path": policy,
        "gemma_tokenizer": tmp_path / "mock-tokenizer",
        "agent_run_id": "mock-agent",
    }
    return state


def test_one_mocked_owner_binds_ready_executes_real_hook_order_and_cleans_up(
    setup: SimpleNamespace,
) -> None:
    summary = local.run_codex_local_session(**setup.arguments)
    output = setup.arguments["output"]
    assert summary["complete_source"] is True
    assert summary["accepted"] is summary["training_qualified"] is False
    assert summary["native_reasoning_quota_satisfied"] is False
    assert summary["codex_provider_usage_known"] is False
    assert (output / "candidate.patch").read_bytes() == b"SYNTHETIC exact submitted diff\r\n"
    assert setup.native_started == setup.native_stopped == setup.context_stopped == 1
    assert setup.encoding_called == 1
    assert summary["cleanup"]["remaining_empty"] is True
    assert [response["status"] for response in setup.responses] == [
        "executed",
        "executed",
        "finished",
    ]
    assert len(list((output / "budgets").glob("answered-*.json"))) == 2


def test_budget_failure_keeps_actual_observation_blocks_next_action_and_cleans_up(
    setup: SimpleNamespace,
) -> None:
    setup.budget_failure = True
    summary = local.run_codex_local_session(**setup.arguments)
    assert summary["complete_source"] is False
    response = setup.responses[0]
    assert response["status"] == "blocked"
    assert response["result"] == {"content": "SYNTHETIC SDK observation"}
    final_journal = json.loads(
        (setup.arguments["output"] / "demonstration-final.json").read_bytes()
    )
    assert demonstration_view(final_journal).messages[-1] == response["tool_message"]
    assert setup.encoding_called == 0
    assert setup.native_stopped == setup.context_stopped == 1


@pytest.mark.parametrize("bad", ["private_field", "snapshot_hash", "image_tag"])
def test_unpinned_or_private_setup_refuses_before_native_or_sdk_start(
    setup: SimpleNamespace, bad: str
) -> None:
    if bad == "private_field":
        path = setup.arguments["public_task_path"]
        task = json.loads(path.read_bytes())
        task["patch"] = "PRIVATE patch must not enter a public task"
        path.write_text(json.dumps(task))
        setup.arguments["task_packet_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    elif bad == "snapshot_hash":
        setup.arguments["snapshot_sha256"] = "0" * 64
    else:
        setup.arguments["image_id"] = "mutable-image:latest"
    summary = local.run_codex_local_session(**setup.arguments)
    assert summary["complete_source"] is False
    assert summary["technical_error"]
    assert setup.native_started == 0


def test_sdk_context_setup_failure_still_removes_the_single_owned_container(
    setup: SimpleNamespace,
) -> None:
    setup.context_failure = True
    summary = local.run_codex_local_session(**setup.arguments)
    assert summary["complete_source"] is False
    assert "initialization failure" in summary["technical_error"]["message"]
    assert setup.native_started == setup.native_stopped == 1
    assert setup.context_stopped == 0
    assert summary["cleanup"]["remaining_empty"] is True


def test_owner_output_is_never_resumed_or_overwritten(setup: SimpleNamespace) -> None:
    setup.arguments["output"].mkdir()
    with pytest.raises(FileExistsError):
        local.run_codex_local_session(**setup.arguments)
    assert setup.native_started == 0
