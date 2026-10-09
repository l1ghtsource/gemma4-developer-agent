import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from gemma4_agent.harnesses import native_socket
from gemma4_agent.harnesses.native_provider_budget import (
    PROVIDER_WINDOW_POLICY,
    ProviderBudgetBridge,
)
from gemma4_agent.harnesses.native_socket import SocketRelay
from gemma4_agent.harnesses.native_transport import NativeTransportError

CONTAINER_RUNTIME = "/tmp/native-opencode"
CONTAINER_MODEL_PORT = 39128
MODEL_ALIAS = "gemma-4-31b-it"
PROVIDER_ALIAS = "gemma-local"
OPENCODE_WINDOW_POLICY: dict[str, Any] = {
    "name": "opencode-window-v2",
    "provider_window_policy": PROVIDER_WINDOW_POLICY,
    "task_instruction": "Implement the issue below in the current repository at /workspace. Verify the changes with relevant visible repository tests and leave the edits in the workspace.",
    "tool_output": {"max_lines": 300, "max_bytes": 12000},
    "changes": "Explicit task intent, supported native tool previews and an exact bounded provider view; original CLI, system/tool prompts, tools, child agents, sampling, reasoning and compaction remain.",
}


def opencode_settings(model: str, window_policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Use one local model for the original main, small and inherited agent roles."""
    selected = f"{PROVIDER_ALIAS}/{MODEL_ALIAS}"
    settings: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "model": selected,
        "small_model": selected,
        "enabled_providers": [PROVIDER_ALIAS],
        "autoupdate": False,
        "share": "disabled",
        "provider": {
            PROVIDER_ALIAS: {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local Gemma",
                "options": {
                    "baseURL": f"http://127.0.0.1:{CONTAINER_MODEL_PORT}/v1",
                    "apiKey": "EMPTY",
                },
                "models": {
                    MODEL_ALIAS: {
                        "id": model,
                        "name": "Gemma 4 31B IT",
                        "family": "gemma",
                        "tool_call": True,
                        "reasoning": True,
                        "temperature": True,
                        "limit": {"context": 32768, "output": 16384},
                        "modalities": {"input": ["text"], "output": ["text"]},
                    }
                },
            }
        },
    }
    if window_policy is not None:
        if window_policy != OPENCODE_WINDOW_POLICY:
            raise ValueError("Unknown frozen OpenCode window policy")
        settings["tool_output"] = window_policy["tool_output"]
    return settings


def opencode_events(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Read the authors' CLI event format without inventing a terminal envelope."""
    try:
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise NativeTransportError("OpenCode CLI event stream is not complete JSON") from error
    sessions = {event.get("sessionID") for event in events}
    if not events or len(sessions) != 1 or not isinstance(next(iter(sessions)), str):
        raise NativeTransportError("OpenCode CLI did not emit one identified session")
    session_id = next(iter(sessions))
    if not re.fullmatch(r"ses_[A-Za-z0-9]+", session_id):
        raise NativeTransportError("OpenCode CLI emitted an invalid session ID")
    return events, session_id


def completed_session(data: dict[str, Any], session_id: str) -> bool:
    """Require a completed native assistant response and no unfinished tool calls."""
    if data.get("info", {}).get("id") != session_id:
        raise NativeTransportError("OpenCode export differs from the executed CLI session")
    messages = data.get("messages", [])
    assistants = [
        message for message in messages if message.get("info", {}).get("role") == "assistant"
    ]
    if not assistants:
        return False
    for message in assistants:
        info = message["info"]
        if info.get("providerID") != PROVIDER_ALIAS or info.get("modelID") != MODEL_ALIAS:
            raise NativeTransportError("OpenCode assistant used a different configured model")
        for part in message.get("parts", []):
            if part.get("type") == "tool" and part.get("state", {}).get("status") not in {
                "completed",
                "error",
            }:
                return False
    final = assistants[-1]["info"]
    return (
        not final.get("error")
        and bool(final.get("time", {}).get("completed"))
        and final.get("finish")
        not in {
            None,
            "tool-calls",
            "unknown",
        }
    )


def child_sessions(data: dict[str, Any]) -> set[str]:
    """Discover child session IDs from the original task tool metadata."""
    return {
        session_id
        for message in data.get("messages", [])
        for part in message.get("parts", [])
        if part.get("type") == "tool" and part.get("tool") == "task"
        if isinstance(session_id := part.get("state", {}).get("metadata", {}).get("sessionId"), str)
    }


def export_native_session(
    command: list[str], session_id: str, directory: Path, output: Path
) -> dict[str, Any]:
    """Give the original CLI a regular stdout file before its native process exit."""
    if not re.fullmatch(r"ses_[A-Za-z0-9]+", session_id):
        raise NativeTransportError("OpenCode export has an invalid session ID")
    name = session_id + ".export.json"
    script = (
        "exec "
        + shlex.join([command[-1], "export", session_id])
        + " > "
        + shlex.quote(CONTAINER_RUNTIME + "/" + name)
    )
    exported = subprocess.run([*command[:-1], "sh", "-c", script], capture_output=True, text=True)
    (output / (session_id + ".export.stderr.log")).write_text(exported.stderr)
    path = directory / name
    if exported.returncode or not path.is_file():
        raise NativeTransportError("OpenCode could not export its executed native session")
    raw = path.read_bytes()
    (output / name).write_bytes(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise NativeTransportError("OpenCode native session export is incomplete JSON") from error
    if not isinstance(data, dict):
        raise NativeTransportError("OpenCode native session export is not an object")
    return data


def export_workspace_patch(container: str, base_commit: str) -> str:
    """Preserve the real index and include agent commits and untracked files."""
    program = (
        "set -eu; export GIT_INDEX_FILE=/tmp/native-opencode/export.index; "
        'rm -f "$GIT_INDEX_FILE"; git read-tree '
        + shlex.quote(base_commit)
        + "; git add -A -- .; git diff --cached --binary "
        + shlex.quote(base_commit)
        + " --"
    )
    return subprocess.check_output(
        ["docker", "exec", "-w", "/workspace", container, "bash", "-c", program], text=True
    )


def wait_container_relay(container: str) -> None:
    code = (
        "import socket; "
        f"s=socket.create_connection(('127.0.0.1',{CONTAINER_MODEL_PORT}),timeout=1); "
        "s.close()"
    )
    start = time.monotonic()
    while time.monotonic() - start < 30:
        result = subprocess.run(
            ["docker", "exec", container, "python", "-I", "-S", "-c", code],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return
        time.sleep(0.2)
    raise NativeTransportError("OpenCode model relay failed to start")


def run_opencode(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Run the unchanged release CLI and export its original session and successful edits."""
    container = request["container_id"]
    endpoint = urlsplit(request["api_base"])
    if (
        endpoint.scheme != "http"
        or endpoint.hostname not in {"127.0.0.1", "localhost"}
        or endpoint.path.rstrip("/") != "/v1"
        or endpoint.port is None
    ):
        raise NativeTransportError("OpenCode requires the local audited model endpoint")
    mounts = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]["Mounts"]
    temporary = next(Path(m["Source"]) for m in mounts if m["Destination"] == "/tmp")
    directory = temporary / "native-opencode"
    directory.mkdir()
    with tarfile.open(request["opencode_archive"]) as archive:
        archive.extractall(directory, filter="data")
    shutil.copyfile(native_socket.__file__, directory / "native_socket.py")
    home = directory / "home"
    home.mkdir()
    binaries = home / "cache/opencode/bin"
    binaries.mkdir(parents=True)
    shutil.copy2(request["opencode_ripgrep"], binaries / "rg")
    model = request["model_name"].removeprefix("openai/")
    window_policy = request.get("opencode_window_policy")
    settings = opencode_settings(model, window_policy)
    prompt = (
        window_policy["task_instruction"] + "\n\n" + request["problem_statement"]
        if window_policy is not None
        else request["problem_statement"]
    )
    (output / "task_prompt.txt").write_text(prompt)
    (directory / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    (output / "effective_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    base_commit = subprocess.check_output(
        ["docker", "exec", "-w", "/workspace", container, "git", "rev-parse", "HEAD"],
        text=True,
    ).strip()
    link_dir = Path(tempfile.mkdtemp(prefix="g4opencode-", dir="/tmp"))
    (link_dir / "data").symlink_to(temporary, target_is_directory=True)
    budget = (
        ProviderBudgetBridge(
            request["api_base"],
            output,
            request["provider_budget_policy"],
            window_policy["provider_window_policy"] if window_policy is not None else None,
        )
        if request.get("provider_budget_policy") is not None
        else None
    )
    relay = SocketRelay(
        link_dir / "data/model.sock",
        budget.address if budget is not None else (endpoint.hostname, endpoint.port),
    )
    try:
        if budget is not None:
            budget.start()
        relay.start()
        code = (
            f"import sys; sys.path.insert(0,{CONTAINER_RUNTIME!r}); "
            "from pathlib import Path; from native_socket import serve_tcp_to_unix; "
            f"serve_tcp_to_unix(Path('/tmp/model.sock'),{CONTAINER_MODEL_PORT})"
        )
        subprocess.run(
            [
                "docker",
                "exec",
                "-d",
                container,
                "bash",
                "-c",
                "exec python -I -S -c "
                + shlex.quote(code)
                + " > /tmp/native-opencode/relay.log 2>&1",
            ],
            check=True,
        )
        wait_container_relay(container)
        command = ["docker", "exec", "-i", "-w", "/workspace"]
        for key, value in {
            "OPENCODE_TEST_HOME": f"{CONTAINER_RUNTIME}/home",
            "XDG_CONFIG_HOME": f"{CONTAINER_RUNTIME}/home/config",
            "XDG_CACHE_HOME": f"{CONTAINER_RUNTIME}/home/cache",
            "XDG_DATA_HOME": f"{CONTAINER_RUNTIME}/home/data",
            "XDG_STATE_HOME": f"{CONTAINER_RUNTIME}/home/state",
            "OPENCODE_CONFIG": f"{CONTAINER_RUNTIME}/config.json",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_SHARE": "1",
            "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
        }.items():
            command.extend(["--env", key + "=" + value])
        command.extend([container, f"{CONTAINER_RUNTIME}/opencode"])
        inference = [
            *command,
            "run",
            "--format",
            "json",
            "--auto",
            "--model",
            f"{PROVIDER_ALIAS}/{MODEL_ALIAS}",
            "--",
            prompt,
        ]
        (output / "command.json").write_text(json.dumps(inference, indent=2) + "\n")
        trajectory = output / "trajectory.jsonl"
        with trajectory.open("w") as stream, (output / "cli.stderr.log").open("w") as errors:
            process = subprocess.run(inference, stdout=stream, stderr=errors)
        events, session_id = opencode_events(trajectory)
        (output / "cli_events.json").write_text(json.dumps(events, indent=2) + "\n")
        session = export_native_session(command, session_id, directory, output)
        (output / "trajectory.json").write_text(json.dumps(session, indent=2) + "\n")
        success = (
            process.returncode == 0
            and not any(event.get("type") == "error" for event in events)
            and completed_session(session, session_id)
        )
        sessions = {session_id: session}
        pending = child_sessions(session)
        children = output / "child_sessions"
        while pending:
            child_id = sorted(pending)[0]
            pending.remove(child_id)
            if not re.fullmatch(r"ses_[A-Za-z0-9]+", child_id):
                raise NativeTransportError("OpenCode task metadata has an invalid child session ID")
            data = export_native_session(command, child_id, directory, output)
            if data.get("info", {}).get("parentID") not in sessions:
                raise NativeTransportError(
                    "OpenCode child export is outside the executed session tree"
                )
            children.mkdir(exist_ok=True)
            (children / f"{child_id}.json").write_text(json.dumps(data, indent=2) + "\n")
            sessions[child_id] = data
            pending |= child_sessions(data) - sessions.keys()
        tools = {
            part["id"]
            for data in sessions.values()
            for message in data.get("messages", [])
            for part in message.get("parts", [])
            if part.get("type") == "tool"
        }
        assistants = [
            m["info"]
            for data in sessions.values()
            for m in data.get("messages", [])
            if m["info"]["role"] == "assistant"
        ]
        if any(
            m.get("providerID") != PROVIDER_ALIAS or m.get("modelID") != MODEL_ALIAS
            for m in assistants
        ):
            raise NativeTransportError("OpenCode child agent used a different configured model")
        source = Path(request["source"])
        prompts = [
            source / "packages/opencode/src/session/prompt/default.txt",
            *(source / "packages/opencode/src/agent/prompt").glob("*.txt"),
        ]
        return {
            "patch": export_workspace_patch(container, base_commit) if success else "",
            "error": None
            if success
            else f"Original OpenCode CLI/session failed, exit {process.returncode}",
            "native_exit_status": "success" if success else "error",
            "native_recipe_complete": success,
            "n_tool_calls": len(tools),
            "n_model_calls": len(assistants),
            "input_tokens": sum(m.get("tokens", {}).get("input", 0) for m in assistants),
            "output_tokens": sum(m.get("tokens", {}).get("output", 0) for m in assistants),
            "max_context_tokens": budget.stats()["max_reserved_context_tokens"]
            if budget is not None
            else None,
            "provider_budget_stats": budget.stats() if budget is not None else None,
            "opencode_window_policy": window_policy,
            "native_sessions": len(sessions),
            "token_usage_note": "Original main and child session exports; side-model requests are additionally counted by the HTTP audit.",
            "relay_errors": relay.errors,
            "native_classes": {
                "agent": "Original OpenCode build agent",
                "runtime": "Authors' standalone Linux release CLI",
            },
            "prompt_sha256": {
                "issue": hashlib.sha256(request["problem_statement"].encode()).hexdigest(),
                **{
                    str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in prompts
                },
            },
        }
    finally:
        relay.stop()
        if budget is not None:
            budget.stop()
        shutil.rmtree(link_dir)
