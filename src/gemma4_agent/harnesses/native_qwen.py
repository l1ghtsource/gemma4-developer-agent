import hashlib
import json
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
from gemma4_agent.harnesses.native_provider_budget import ProviderBudgetBridge
from gemma4_agent.harnesses.native_qwen_context import (
    QWEN_GOAL_POLICY,
    apply_qwen_context,
    qwen_goal_prompt,
)
from gemma4_agent.harnesses.native_socket import SocketRelay
from gemma4_agent.harnesses.native_transport import NativeTransportError

CONTAINER_RUNTIME = "/tmp/native-qwen"
CONTAINER_MODEL_PORT = 39127


def qwen_settings(model: str, goal_policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Configure the original provider adapter without replacing its generation policy."""
    settings: dict[str, Any] = {
        "$version": 4,
        "model": {"name": model},
        "modelProviders": {
            "openai": [
                {
                    "id": model,
                    "envKey": "OPENAI_API_KEY",
                    "baseUrl": f"http://127.0.0.1:{CONTAINER_MODEL_PORT}/v1",
                    "generationConfig": {"contextWindowSize": 32768},
                }
            ]
        },
        "security": {"auth": {"selectedType": "openai"}},
    }
    if goal_policy is not None:
        if goal_policy != QWEN_GOAL_POLICY:
            raise ValueError("Unknown frozen Qwen goal policy")
        settings["model"].update(goal_policy["model_settings"])
        settings["tools"] = goal_policy["tool_settings"]
    return settings


def qwen_messages(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Require the original terminal envelope; a truncated stream is not success."""
    messages = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    results = [message for message in messages if message.get("type") == "result"]
    if len(results) != 1 or messages[-1] is not results[0]:
        raise NativeTransportError("Qwen Code did not emit one terminal result envelope")
    return messages, results[0]


def export_workspace_patch(container: str, base_commit: str) -> str:
    """Export successful CLI edits using a disposable index, including new files."""
    program = (
        "set -eu; export GIT_INDEX_FILE=/tmp/native-qwen/export.index; "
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
    """Wait only for transport startup, without imposing an inference deadline."""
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
    raise NativeTransportError("Qwen Code model relay failed to start")


def run_qwen(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Run the complete upstream headless CLI inside the prepared task container."""
    container = request["container_id"]
    endpoint = urlsplit(request["api_base"])
    if (
        endpoint.scheme != "http"
        or endpoint.hostname not in {"127.0.0.1", "localhost"}
        or endpoint.path.rstrip("/") != "/v1"
        or endpoint.port is None
    ):
        raise NativeTransportError("Qwen Code requires the local audited model endpoint")
    mounts = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]["Mounts"]
    temporary = next(Path(m["Source"]) for m in mounts if m["Destination"] == "/tmp")
    directory = temporary / "native-qwen"
    directory.mkdir()
    with tarfile.open(request["qwen_archive"]) as archive:
        archive.extractall(directory, filter="data")
    context_patch = (
        apply_qwen_context(
            directory / "qwen-code",
            output,
            request["qwen_context_policy"],
            request.get("provider_budget_policy"),
        )
        if request.get("qwen_context_policy") is not None
        else None
    )
    shutil.copyfile(native_socket.__file__, directory / "native_socket.py")
    home = directory / "home"
    home.mkdir()
    model = request["model_name"].removeprefix("openai/")
    goal_policy = request.get("qwen_goal_policy")
    settings = qwen_settings(model, goal_policy)
    prompt = (
        qwen_goal_prompt(request["problem_statement"])
        if goal_policy is not None
        else request["problem_statement"]
    )
    (output / "task_prompt.txt").write_text(prompt)
    (home / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    (output / "effective_config.json").write_text(json.dumps(settings, indent=2) + "\n")
    base_commit = subprocess.check_output(
        ["docker", "exec", "-w", "/workspace", container, "git", "rev-parse", "HEAD"],
        text=True,
    ).strip()
    link_dir = Path(tempfile.mkdtemp(prefix="g4qwen-", dir="/tmp"))
    (link_dir / "data").symlink_to(temporary, target_is_directory=True)
    budget = (
        ProviderBudgetBridge(request["api_base"], output, request["provider_budget_policy"])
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
                "exec python -I -S -c " + shlex.quote(code) + " > /tmp/native-qwen/relay.log 2>&1",
            ],
            check=True,
        )
        wait_container_relay(container)
        command = [
            "docker",
            "exec",
            "-i",
            "-w",
            "/workspace",
            "--env",
            f"QWEN_HOME={CONTAINER_RUNTIME}/home",
            "--env",
            "OPENAI_API_KEY=EMPTY",
            container,
            f"{CONTAINER_RUNTIME}/qwen-code/bin/qwen",
            "--auth-type",
            "openai",
            "--model",
            model,
            "--approval-mode",
            "yolo",
            "--output-format",
            "stream-json",
            "--prompt",
            prompt,
        ]
        (output / "command.json").write_text(json.dumps(command, indent=2) + "\n")
        trajectory = output / "trajectory.jsonl"
        with trajectory.open("w") as stream, (output / "cli.stderr.log").open("w") as errors:
            process = subprocess.run(command, stdout=stream, stderr=errors)
        messages, terminal = qwen_messages(trajectory)
        (output / "trajectory.json").write_text(json.dumps(messages, indent=2) + "\n")
        tool_ids = {
            block["id"]
            for message in messages
            if message.get("type") == "assistant"
            for block in message.get("message", {}).get("content", [])
            if isinstance(block, dict) and block.get("type") == "tool_use"
        }
        usage = terminal.get("usage", {})
        success = (
            process.returncode == 0
            and terminal.get("subtype") == "success"
            and terminal.get("is_error") is False
        )
        error = None if success else terminal.get("error", {}).get("message")
        if not success and not error:
            error = f"Native Qwen Code exited {process.returncode}: {terminal.get('subtype')}"
        return {
            "patch": export_workspace_patch(container, base_commit) if success else "",
            "error": error,
            "native_exit_status": terminal.get("subtype"),
            "n_tool_calls": len(tool_ids),
            "n_model_calls": terminal.get("num_turns", 0),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "max_context_tokens": budget.stats()["max_reserved_context_tokens"]
            if budget is not None
            else None,
            "provider_budget_stats": budget.stats() if budget is not None else None,
            "qwen_context_patch": context_patch,
            "qwen_goal_policy": goal_policy,
            "goal_states": [
                message["event"]["goal_state"]
                for message in messages
                if message.get("type") == "stream_event"
                and message.get("event", {}).get("type") == "goal_state"
            ],
            "token_usage_note": "Original CLI usage; num_turns counts native turns, not all side-model API requests. The audited HTTP count records actual requests.",
            "relay_errors": relay.errors,
            "native_classes": {
                "agent": "Original Qwen Code headless CLI",
                "runtime": "Original standalone Node.js bundle and native tools",
            },
            "prompt_sha256": {
                "issue": hashlib.sha256(request["problem_statement"].encode()).hexdigest()
            },
        }
    finally:
        relay.stop()
        if budget is not None:
            budget.stop()
        shutil.rmtree(link_dir)
