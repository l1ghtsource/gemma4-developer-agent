import hashlib
import inspect
import json
import os
import socket
import stat
import struct
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.action_wire import _validate_arguments
from gemma4_agent.trajectories.codex_demonstrations import (
    demonstration_view,
    record_demonstration_action,
    record_demonstration_final,
    record_demonstration_result,
)

MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_ACTIONS = 59


def _encode(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Request repeats a JSON key")
        value[key] = item
    return value


def _nonfinite(value: str) -> Any:
    raise ValueError("Request contains nonfinite JSON: " + value)


def _decode(raw: bytes) -> Any:
    decoded = json.loads(raw, object_pairs_hook=_unique, parse_constant=_nonfinite)
    _encode(decoded)
    return decoded


def _private_directory(path: Path, *, new: bool) -> None:
    path.mkdir(mode=0o700, parents=False, exist_ok=not new)
    details = path.lstat()
    if not stat.S_ISDIR(details.st_mode) or details.st_uid != os.getuid():
        raise ValueError("Bridge directory must be an owned real directory")
    if stat.S_IMODE(details.st_mode) != 0o700:
        raise ValueError("Bridge directory must already have mode 0700")


def _write_once(path: Path, raw: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _append(path: Path, value: Any) -> None:
    with path.open("ab") as stream:
        stream.write(_encode(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


class CodexBridgeSession:
    """Dispatch only injected existing SDK functions; do not authenticate model or SDK origin."""

    def __init__(
        self,
        directory: Path,
        journal: dict[str, Any],
        functions: dict[str, Any],
        *,
        answered_action_validator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        deadline: float | None = None,
    ) -> None:
        view = demonstration_view(journal)
        if journal["events"] or view.finished:
            raise ValueError("Bridge sessions cannot resume an existing demonstration")
        declared = {tool["function"]["name"] for tool in journal["tools"]}
        if set(functions) != declared or any(
            not callable(function) for function in functions.values()
        ):
            raise ValueError("Bridge functions must exactly match the original SDK declarations")
        if journal["max_rationale_chars"] > 2000:
            raise ValueError("Bridge action rationale is capped at 2000 characters")
        _private_directory(directory, new=True)
        _private_directory(directory / "captures", new=True)
        self.directory = directory
        self.journal = deepcopy(journal)
        self.functions = dict(functions)
        self.answered_action_validator = answered_action_validator
        self.deadline = deadline
        self._lock = threading.Lock()
        self._requests = 0
        self._snapshots = 0
        self._blocked: str | None = None
        for name in ["tools.jsonl", "demonstration.jsonl"]:
            _write_once(directory / name, b"")
        self._persist_journal()
        _write_once(
            directory / "session.json",
            _encode(
                {
                    "schema_version": "codex_existing_sdk_bridge_v1",
                    "rationale_profile": journal["rationale_profile"],
                    "task_id": journal["task_id"],
                    "maximum_sdk_actions": MAX_ACTIONS,
                    "maximum_selected_turns_including_final": MAX_ACTIONS + 1,
                    "provider_usage_known": False,
                    "native_reasoning_captured": False,
                    "source_authenticated": False,
                    "accepted": False,
                    "training_qualified": False,
                    "warning": "Matching captures establish consistency, not independent origin or truth.",
                }
            ),
        )

    def _persist_journal(self) -> None:
        path = self.directory / f"demonstration-{self._snapshots:06d}.json"
        _write_once(path, _encode(self.journal))
        if self.journal["events"]:
            _append(self.directory / "demonstration.jsonl", self.journal["events"][-1])
        self._snapshots += 1

    def status(self) -> dict[str, Any]:
        """Return the complete public context without executing an SDK function."""
        view = demonstration_view(self.journal)
        return {
            "status": "finished" if view.finished else "blocked" if self._blocked else "ready",
            "blocked_reason": self._blocked,
            "messages": view.messages,
            "tools": deepcopy(self.journal["tools"]),
            "actions": view.actions,
            "remaining_action_slots": MAX_ACTIONS - view.actions,
            "submitted": view.submitted,
            "finished": view.finished,
            "pending_call": view.pending_call,
            "journal_head_sha256": view.head_sha256,
            "provider_usage_known": False,
            "native_reasoning_captured": False,
            "accepted": False,
            "training_qualified": False,
        }

    def block(self, reason: str) -> None:
        """Let the session owner stop future dispatch; no corresponding transport request exists."""
        with self._lock:
            self._blocked = reason

    def handle(self, original_request: bytes) -> dict[str, Any]:
        """Capture a request once and execute at most one original declared SDK call."""
        with self._lock:
            self._requests += 1
            capture = self.directory / "captures" / f"{self._requests:06d}"
            _private_directory(capture, new=True)
            _write_once(capture / "request.json", original_request)
            digest = _sha(original_request)
            dispatched = False
            result_captured = False
            started = time.monotonic()
            response: dict[str, Any]
            try:
                if len(original_request) > MAX_FRAME_BYTES:
                    raise ValueError("Request exceeds the bridge frame limit")
                request = _decode(original_request)
                if not isinstance(request, dict):
                    raise ValueError("Request must be a JSON object")
                kind = request.get("type")
                expected = {"type"} if kind == "status" else {"type", "message"}
                if set(request) != expected or kind not in {"status", "action", "final"}:
                    raise ValueError(
                        "Only exact action, final and read-only status requests are supported"
                    )
                if kind == "status":
                    response = self.status()
                elif self._blocked:
                    raise ValueError("Bridge session is blocked; no replay or fallback is allowed")
                elif self.deadline is not None and time.monotonic() >= self.deadline:
                    self._blocked = "factory_deadline"
                    raise ValueError("Factory deadline has elapsed; no further dispatch is allowed")
                elif kind == "final":
                    self.journal = record_demonstration_final(
                        self.journal,
                        request["message"],
                        capture_ref=f"{capture / 'request.json'}#sha256={digest}",
                    )
                    self._persist_journal()
                    response = {"status": "finished", "final": deepcopy(request["message"])}
                else:
                    view = demonstration_view(self.journal)
                    if view.actions >= MAX_ACTIONS:
                        raise ValueError(
                            "Bridge reserves the sixtieth selected turn for the real final"
                        )
                    next_journal = record_demonstration_action(
                        self.journal,
                        request["message"],
                        capture_ref=f"{capture / 'request.json'}#sha256={digest}",
                    )
                    call = demonstration_view(next_journal).pending_call
                    assert call is not None
                    function = call["function"]
                    arguments = _decode(function["arguments"].encode())
                    _validate_arguments(self.journal["tools"], function["name"], arguments)
                    target = self.functions[function["name"]]
                    inspect.signature(target).bind(**arguments)
                    self.journal = next_journal
                    self._persist_journal()
                    _write_once(
                        capture / "dispatch-prepared.json",
                        _encode({"request_sha256": digest, "original_call": call}),
                    )
                    dispatched = True
                    result = target(**arguments)
                    if inspect.isawaitable(result):
                        if inspect.iscoroutine(result):
                            result.close()
                        raise TypeError(
                            "Bridge owner must inject synchronous existing SDK functions"
                        )
                    raw_result = _encode(result)
                    _write_once(capture / "result.json", raw_result)
                    result_captured = True
                    elapsed = time.monotonic() - started
                    tool_row = {
                        "tool": function["name"],
                        "arguments": arguments,
                        "positional": [],
                        "result": result,
                        "wall_s": elapsed,
                        "origin": "injected_existing_sdk_function",
                        "request_sha256": digest,
                        "result_sha256": _sha(raw_result),
                    }
                    _write_once(capture / "tool.json", _encode(tool_row))
                    _append(self.directory / "tools.jsonl", tool_row)
                    observation = {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": function["name"],
                        "content": json.dumps(result, ensure_ascii=False, allow_nan=False),
                    }
                    self.journal = record_demonstration_result(
                        self.journal,
                        observation,
                        capture_ref=f"{capture / 'result.json'}#sha256={_sha(raw_result)}",
                    )
                    self._persist_journal()
                    response = {"status": "executed", "result": result, "tool_message": observation}
                    if self.answered_action_validator is not None:
                        try:
                            validation = self.answered_action_validator(deepcopy(self.journal))
                            if (
                                not isinstance(validation, dict)
                                or type(validation.get("passed")) is not bool
                            ):
                                raise ValueError(
                                    "Owner budget validator returned no explicit boolean pass"
                                )
                        except Exception as exc:
                            validation = {
                                "passed": False,
                                "technical_error": {
                                    "type": type(exc).__name__,
                                    "message": str(exc),
                                },
                            }
                        _write_once(
                            capture / "answered-action-validation.json", _encode(validation)
                        )
                        if not validation["passed"]:
                            self._blocked = "answered_action_budget_refusal"
                            response.update(status="blocked", blocked_reason=self._blocked)
                        response["budget_validation"] = validation
            except Exception as exc:
                self._blocked = self._blocked or (
                    "post_execution_recording_failure"
                    if result_captured
                    else "unknown_execution_result"
                    if dispatched
                    else "request_refused"
                )
                response = {
                    "status": "execution_error" if dispatched else "refused",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "sdk_dispatched": dispatched,
                    "execution_result_unknown": dispatched and not result_captured,
                    "result_captured": result_captured,
                    "retry_allowed": False,
                }
            response.update(
                {
                    "request_sha256": digest,
                    "capture_directory": str(capture),
                    "provider_usage_known": False,
                    "native_reasoning_captured": False,
                    "accepted": False,
                    "training_qualified": False,
                }
            )
            _write_once(capture / "response.json", _encode(response))
            return response


def _receive_exact(connection: socket.socket, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("Bridge connection closed before the complete frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _receive_frame(connection: socket.socket) -> bytes:
    length = struct.unpack("!I", _receive_exact(connection, 4))[0]
    if length > MAX_FRAME_BYTES:
        raise ValueError("Bridge frame exceeds its byte limit")
    return _receive_exact(connection, length)


def _send_frame(connection: socket.socket, body: bytes) -> None:
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError("Bridge response exceeds its byte limit")
    connection.sendall(struct.pack("!I", len(body)) + body)


class CodexBridgeServer:
    """Serve one private local session serially; ownership/setup stays with the caller."""

    def __init__(self, session: CodexBridgeSession, socket_path: Path) -> None:
        _private_directory(socket_path.parent, new=False)
        if socket_path.exists() or socket_path.is_symlink():
            raise FileExistsError("Bridge does not replace an existing socket path")
        self.session = session
        self.socket_path = socket_path
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(socket_path))
        socket_path.chmod(0o600)
        self._inode = socket_path.lstat().st_ino
        self._listener.listen()
        self._listener.settimeout(0.2)

    def serve_forever(self, stop: threading.Event, *, stop_on_terminal: bool = False) -> None:
        while not stop.is_set():
            if stop_on_terminal and self.session.status()["status"] in {"finished", "blocked"}:
                stop.set()
                break
            if self.session.deadline is not None and time.monotonic() >= self.session.deadline:
                self.session.block("factory_deadline")
                stop.set()
                break
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                if stop.is_set():
                    break
                raise
            with connection:
                remaining = (
                    180
                    if self.session.deadline is None
                    else min(180, max(0.001, self.session.deadline - time.monotonic()))
                )
                connection.settimeout(remaining)
                try:
                    response = self.session.handle(_receive_frame(connection))
                    _send_frame(connection, _encode(response))
                except (OSError, ValueError):
                    # A disconnected client never causes an SDK action to be repeated.
                    continue
            if stop_on_terminal and self.session.status()["status"] in {"finished", "blocked"}:
                stop.set()

    def close(self) -> None:
        self._listener.close()
        if self.socket_path.exists() and self.socket_path.lstat().st_ino == self._inode:
            self.socket_path.unlink()


def request_codex_bridge(socket_path: Path, request_bytes: bytes, *, timeout: float = 180) -> Any:
    """Send original request-file bytes once; there is no transport or action retry."""
    if len(request_bytes) > MAX_FRAME_BYTES:
        raise ValueError("Request exceeds the bridge frame limit")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(socket_path))
        _send_frame(connection, request_bytes)
        return _decode(_receive_frame(connection))
