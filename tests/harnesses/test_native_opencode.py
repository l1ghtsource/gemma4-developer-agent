import json
import subprocess
from pathlib import Path

import pytest

from gemma4_agent.harnesses.native_opencode import (
    MODEL_ALIAS,
    PROVIDER_ALIAS,
    child_sessions,
    completed_session,
    export_native_session,
    export_workspace_patch,
    opencode_events,
)
from gemma4_agent.harnesses.native_transport import NativeTransportError


@pytest.fixture
def session() -> dict:
    return {
        "info": {"id": "ses_fixture"},
        "messages": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Fix it"}]},
            {
                "info": {
                    "role": "assistant",
                    "providerID": PROVIDER_ALIAS,
                    "modelID": MODEL_ALIAS,
                    "finish": "stop",
                    "time": {"completed": 42},
                },
                "parts": [{"type": "tool", "id": "prt_tool", "state": {"status": "completed"}}],
            },
        ],
    }


@pytest.mark.parametrize(
    "events",
    [
        [],
        [{"type": "text"}],
        [{"sessionID": "ses_one"}, {"sessionID": "ses_two"}],
        [{"sessionID": "../../elsewhere"}],
    ],
)
def test_cli_requires_one_valid_identified_session(tmp_path: Path, events: list[dict]) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(NativeTransportError, match="session"):
        opencode_events(path)


def test_original_events_do_not_need_an_invented_terminal_result(tmp_path: Path) -> None:
    events = [
        {"type": "step_finish", "sessionID": "ses_fixture", "part": {"reason": "stop"}},
        {"type": "text", "sessionID": "ses_fixture", "part": {"text": "Done"}},
    ]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert opencode_events(path) == (events, "ses_fixture")


@pytest.mark.parametrize("content", [{"messages": ["x" * 1_000_000]}, {"messages": []}])
def test_native_export_reads_full_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: dict
) -> None:
    directory = tmp_path / "runtime"
    directory.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    raw = json.dumps(content).encode()

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        assert command[-3:-1] == ["sh", "-c"]
        assert " > /tmp/native-opencode/ses_fixture.export.json" in command[-1]
        (directory / "ses_fixture.export.json").write_bytes(raw)
        return subprocess.CompletedProcess(command, 0, stdout="truncated pipe", stderr="")

    monkeypatch.setattr("gemma4_agent.harnesses.native_opencode.subprocess.run", run)
    data = export_native_session(
        ["docker", "exec", "container", "/tmp/native-opencode/opencode"],
        "ses_fixture",
        directory,
        output,
    )
    assert data == content
    assert (output / "ses_fixture.export.json").read_bytes() == raw


def test_truncated_native_export_is_a_compatibility_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ses_fixture.export.json").write_text('{"messages":')
    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_opencode.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout="", stderr=""),
    )
    with pytest.raises(NativeTransportError, match="incomplete JSON"):
        export_native_session(
            ["docker", "exec", "container", "opencode"], "ses_fixture", tmp_path, tmp_path
        )


def test_incomplete_json_stream_is_a_transport_failure(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"type": "text",')
    with pytest.raises(NativeTransportError, match="complete JSON"):
        opencode_events(path)


@pytest.mark.parametrize("state", ["pending", "running"])
def test_successful_exit_cannot_accept_unfinished_native_tools(session: dict, state: str) -> None:
    session["messages"][-1]["parts"][0]["state"]["status"] = state
    assert not completed_session(session, "ses_fixture")


@pytest.mark.parametrize("finish", [None, "tool-calls", "unknown"])
def test_export_requires_completed_assistant_response(session: dict, finish: str | None) -> None:
    session["messages"][-1]["info"]["finish"] = finish
    assert not completed_session(session, "ses_fixture")


def test_native_recovery_and_handled_tool_error_are_preserved(session: dict) -> None:
    earlier = session["messages"][-1] | {
        "info": session["messages"][-1]["info"] | {"error": {"name": "RetryableError"}},
        "parts": [{"type": "tool", "id": "prt_old", "state": {"status": "error"}}],
    }
    session["messages"].insert(1, earlier)
    assert completed_session(session, "ses_fixture")


def test_failed_final_response_is_not_salvaged_as_success(session: dict) -> None:
    session["messages"][-1]["info"]["error"] = {"name": "APIError"}
    assert not completed_session(session, "ses_fixture")


def test_foreign_session_and_model_are_rejected(session: dict) -> None:
    with pytest.raises(NativeTransportError, match="session"):
        completed_session(session, "ses_different")
    session["messages"][-1]["info"]["modelID"] = "other-model"
    with pytest.raises(NativeTransportError, match="model"):
        completed_session(session, "ses_fixture")


def test_child_sessions_use_native_task_metadata(session: dict) -> None:
    session["messages"][-1]["parts"] = [
        {"type": "tool", "tool": "task", "state": {"metadata": {"sessionId": "ses_child"}}},
        {"type": "tool", "tool": "read", "state": {"metadata": {"sessionId": "ignored"}}},
        {"type": "text", "text": "ses_in_text"},
    ]
    assert child_sessions(session) == {"ses_child"}


def test_export_includes_commits_and_new_files_without_changing_real_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True)

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (repo / "original.py").write_text("VALUE = 1\n")
    git("add", ".")
    git("commit", "-qm", "Base")
    base = git("rev-parse", "HEAD").strip()
    (repo / "original.py").write_text("VALUE = 2\n")
    git("commit", "-qam", "Agent commit")
    (repo / "created.py").write_text("NEW = True\n")
    index = (repo / ".git/index").read_bytes()
    original = subprocess.check_output

    def docker_command(command: list[str], **kwargs: object) -> str:
        assert command[:6] == ["docker", "exec", "-w", "/workspace", "container", "bash"]
        script = command[-1].replace("/tmp/native-opencode/export.index", str(tmp_path / "index"))
        return original(["bash", "-c", script], cwd=repo, text=True)

    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_opencode.subprocess.check_output", docker_command
    )
    patch = export_workspace_patch("container", base)
    assert "+VALUE = 2" in patch
    assert "+NEW = True" in patch
    assert (repo / ".git/index").read_bytes() == index
