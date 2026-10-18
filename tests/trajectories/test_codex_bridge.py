import json
import stat
import tempfile
import threading
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories import codex_bridge
from gemma4_agent.trajectories.codex_bridge import (
    CodexBridgeServer,
    CodexBridgeSession,
    request_codex_bridge,
)
from gemma4_agent.trajectories.codex_demonstrations import demonstration_view, new_demonstration


def source_journal() -> dict[str, Any]:
    return new_demonstration(
        task_id="mock-existing-sdk-bridge",
        task_packet_sha256="a" * 64,
        agent_run_id="mock-agent",
        public_prefix=[
            {"role": "system", "content": "Use the original public SDK."},
            {"role": "user", "content": "Fix an absent-entry lookup."},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filepath": {"type": "string"},
                            "start_line": {"type": "integer", "nullable": True},
                        },
                        "required": ["filepath"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_patch",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ],
    )


def request(
    name: str = "read_file", identifier: str = "read-1", arguments: str | None = None
) -> bytes:
    return json.dumps(
        {
            "type": "action",
            "message": {
                "role": "assistant",
                "content": "I will inspect the missing-entry lookup before choosing a change.",
                "tool_calls": [
                    {
                        "id": identifier,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arguments
                            if arguments is not None
                            else "{}"
                            if name == "submit_patch"
                            else ' {"filepath":"lookup.py"}\r\n',
                        },
                    }
                ],
            },
        },
        ensure_ascii=False,
    ).encode()


def final() -> bytes:
    return json.dumps(
        {"type": "final", "message": {"role": "assistant", "content": "Updated the lookup."}}
    ).encode()


@pytest.fixture
def session(tmp_path: Path) -> tuple[CodexBridgeSession, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def read_file(filepath: str, start_line: int | None = None) -> dict[str, Any]:
        calls.append({"filepath": filepath, "start_line": start_line})
        return {"content": "SYNTHETIC: return entries[key]", "line": start_line}

    def submit_patch() -> dict[str, Any]:
        calls.append({"submit_patch": True})
        return {"status": "submitted", "patch": "SYNTHETIC_PATCH"}

    bridge = CodexBridgeSession(
        tmp_path / "session",
        source_journal(),
        {"read_file": read_file, "submit_patch": submit_patch},
    )
    return bridge, calls


def test_raw_request_and_action_journal_are_saved_before_exactly_one_dispatch(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "session"
    raw = request()
    seen = []

    def read_file(filepath: str, start_line: int | None = None) -> dict[str, str]:
        assert (directory / "captures/000001/request.json").read_bytes() == raw
        before = json.loads((directory / "demonstration-000001.json").read_bytes())
        assert demonstration_view(before).pending_call is not None
        assert before["events"][0]["message"] == json.loads(raw)["message"]
        assert not (directory / "captures/000001/result.json").exists()
        seen.append(filepath)
        return {"actual_mock_result": "λ\r\nOriginal mock result."}

    bridge = CodexBridgeSession(
        directory, source_journal(), {"read_file": read_file, "submit_patch": lambda: {}}
    )
    answer = bridge.handle(raw)
    assert answer["status"] == "executed"
    assert seen == ["lookup.py"]
    assert answer["result"] == {"actual_mock_result": "λ\r\nOriginal mock result."}
    assert json.loads((directory / "captures/000001/result.json").read_bytes()) == answer["result"]
    tool_row = json.loads((directory / "tools.jsonl").read_text())
    assert tool_row["result"] == answer["result"]
    assert tool_row["arguments"] == {"filepath": "lookup.py"}
    assert demonstration_view(bridge.journal).messages[-1] == answer["tool_message"]
    assert answer["provider_usage_known"] is False
    assert answer["native_reasoning_captured"] is False


@pytest.mark.parametrize(
    "arguments",
    ['{"filepath":5}', '{"filepath":"x","start_line":true}', '{"filepath":"x","extra":1}', "{}"],
)
def test_schema_refusal_preserves_request_and_never_dispatches_or_repairs(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]], arguments: str
) -> None:
    bridge, calls = session
    raw = request(arguments=arguments)
    answer = bridge.handle(raw)
    assert answer["status"] == "refused"
    assert answer["sdk_dispatched"] is False
    assert calls == []
    assert bridge.journal["events"] == []
    capture = Path(answer["capture_directory"])
    assert (capture / "request.json").read_bytes() == raw
    assert not (capture / "result.json").exists()
    assert bridge.status()["status"] == "blocked"


def test_existing_nullable_semantics_and_whole_original_arguments_are_retained(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    raw = request(arguments=' {"filepath":"lookup.py", "start_line":null}\n')
    answer = bridge.handle(raw)
    assert answer["status"] == "executed"
    assert calls == [{"filepath": "lookup.py", "start_line": None}]
    original = json.loads(raw)["message"]
    assert bridge.journal["events"][0]["message"] == original


def test_signature_mismatch_refuses_before_dispatch_even_if_declared_schema_accepts(
    tmp_path: Path,
) -> None:
    calls = []

    def no_parameters() -> dict[str, str]:
        calls.append("executed")
        return {}

    bridge = CodexBridgeSession(
        tmp_path / "session",
        source_journal(),
        {"read_file": no_parameters, "submit_patch": no_parameters},
    )
    answer = bridge.handle(request())
    assert answer["status"] == "refused"
    assert answer["error_type"] == "TypeError"
    assert calls == []


def test_real_sdk_refusal_is_recorded_as_a_result_without_becoming_an_execution_exception(
    tmp_path: Path,
) -> None:
    def read_file(filepath: str, start_line: int | None = None) -> dict[str, str]:
        return {"status": "error", "error_type": "FileReadError", "path": filepath}

    bridge = CodexBridgeSession(
        tmp_path / "session", source_journal(), {"read_file": read_file, "submit_patch": lambda: {}}
    )
    answer = bridge.handle(request())
    assert answer["status"] == "executed"
    assert answer["result"]["error_type"] == "FileReadError"
    assert bridge.status()["status"] == "ready"
    assert demonstration_view(bridge.journal).pending_call is None


def test_exception_preserves_pending_unknown_and_cannot_dispatch_a_retry(tmp_path: Path) -> None:
    calls = []

    def read_file(filepath: str, start_line: int | None = None) -> dict[str, Any]:
        calls.append(filepath)
        raise TimeoutError("Original mocked SDK timeout.")

    bridge = CodexBridgeSession(
        tmp_path / "session", source_journal(), {"read_file": read_file, "submit_patch": lambda: {}}
    )
    failed = bridge.handle(request())
    assert failed["status"] == "execution_error"
    assert failed["execution_result_unknown"] is True
    assert failed["retry_allowed"] is False
    assert demonstration_view(bridge.journal).pending_call is not None
    assert not (Path(failed["capture_directory"]) / "result.json").exists()
    assert bridge.handle(request())["status"] == "refused"
    assert calls == ["lookup.py"]
    assert bridge.handle(b'{"type":"status"}')["status"] == "blocked"


def test_transport_repeat_does_not_repeat_an_already_executed_call(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    assert bridge.handle(request())["status"] == "executed"
    assert bridge.handle(request())["status"] == "refused"
    assert len(calls) == 1


def test_post_execution_recording_error_retains_the_known_captured_result(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge, calls = session
    original_append = codex_bridge._append

    def fail_tools_append(path: Path, value: Any) -> None:
        if path.name == "tools.jsonl":
            raise OSError("Mocked append failure after actual result capture.")
        original_append(path, value)

    monkeypatch.setattr(codex_bridge, "_append", fail_tools_append)
    response = bridge.handle(request())
    assert response["status"] == "execution_error"
    assert response["sdk_dispatched"] is True
    assert response["result_captured"] is True
    assert response["execution_result_unknown"] is False
    assert (Path(response["capture_directory"]) / "result.json").exists()
    assert bridge.status()["blocked_reason"] == "post_execution_recording_failure"
    assert len(calls) == 1


@pytest.mark.parametrize(
    "raw",
    [b'{"type":"python","message":"print(1)"}', b'{"type":"status","type":"action"}', b"[]"],
)
def test_unknown_or_malformed_requests_have_no_execution_route(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]], raw: bytes
) -> None:
    bridge, calls = session
    answer = bridge.handle(raw)
    assert answer["status"] == "refused"
    assert calls == []
    assert (Path(answer["capture_directory"]) / "request.json").read_bytes() == raw


def test_submit_result_then_real_final_is_terminal(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    assert bridge.handle(request("submit_patch", "submit-1"))["status"] == "executed"
    assert bridge.handle(final())["status"] == "finished"
    before = json.loads(json.dumps(bridge.journal))
    assert bridge.handle(request())["status"] == "refused"
    assert bridge.journal == before
    assert calls == [{"submit_patch": True}]


def test_exactly_59_actions_leave_one_final_turn(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    for index in range(58):
        assert bridge.handle(request(identifier=f"read-{index}"))["status"] == "executed"
    assert bridge.handle(request("submit_patch", "submit-1"))["status"] == "executed"
    assert bridge.handle(final())["status"] == "finished"
    assert len(calls) == 59
    assert sum(message["role"] == "assistant" for message in bridge.status()["messages"]) == 60


def test_sixtieth_action_is_refused_before_dispatch(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    for index in range(59):
        assert bridge.handle(request(identifier=f"read-{index}"))["status"] == "executed"
    refused = bridge.handle(request("submit_patch", "submit-1"))
    assert refused["status"] == "refused"
    assert "sixtieth" in refused["error"]
    assert len(calls) == 59


def test_status_is_read_only_and_captures_remain_private(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    before = json.loads(json.dumps(bridge.journal))
    response = bridge.handle(b' {"type":"status"}\r\n')
    assert bridge.journal == before
    assert calls == []
    assert response["provider_usage_known"] is False
    assert stat.S_IMODE(bridge.directory.stat().st_mode) == 0o700
    capture = Path(response["capture_directory"])
    assert stat.S_IMODE(capture.stat().st_mode) == 0o700
    assert stat.S_IMODE((capture / "request.json").stat().st_mode) == 0o600


def test_socket_client_dispatches_once_and_socket_is_private(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]],
) -> None:
    bridge, calls = session
    with tempfile.TemporaryDirectory(prefix="cxb-", dir="/tmp") as parent:
        socket_path = Path(parent) / "bridge.sock"
        server = CodexBridgeServer(bridge, socket_path)
        stop = threading.Event()
        worker = threading.Thread(target=server.serve_forever, args=(stop,))
        worker.start()
        try:
            assert stat.S_IMODE(socket_path.stat().st_mode) == 0o600
            response = request_codex_bridge(socket_path, request())
            assert response["status"] == "executed"
            assert calls == [{"filepath": "lookup.py", "start_line": None}]
            assert request_codex_bridge(socket_path, b'{"type":"status"}')["actions"] == 1
        finally:
            stop.set()
            worker.join(timeout=2)
            server.close()
        assert not worker.is_alive()
        assert not socket_path.exists()


def test_existing_output_and_unsafe_socket_parent_are_never_reused(
    session: tuple[CodexBridgeSession, list[dict[str, Any]]], tmp_path: Path
) -> None:
    bridge, _calls = session
    with pytest.raises(FileExistsError):
        CodexBridgeSession(bridge.directory, source_journal(), bridge.functions)
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir(mode=0o755)
    with pytest.raises(ValueError, match="0700"):
        CodexBridgeServer(bridge, unsafe / "bridge.sock")
