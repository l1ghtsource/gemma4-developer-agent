import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from copy import deepcopy
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any

from gemma4_agent.trajectories.agent import context, instrument_tools
from gemma4_agent.trajectories.budgets import check_limits
from gemma4_agent.trajectories.codex_bridge import CodexBridgeServer, CodexBridgeSession
from gemma4_agent.trajectories.codex_demonstrations import demonstration_view, new_demonstration
from gemma4_agent.trajectories.codex_encoding import (
    GEMMA_ASSET_SHA256,
    GEMMA_REVISION,
    prepare_observable_encoding_review,
    project_observable_demonstration,
)
from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits
from gemma4_agent.trajectories.natural import public_prefix, public_tool_declarations
from gemma4_agent.trajectories.sandbox import NativeSandbox

PUBLIC_TASK_KEYS = frozenset({"instance_id", "repo", "base_commit", "problem_statement"})
CODEX_EXTRACTION_PROFILE = "preserve_safe_original_symlinks_v1"


def _sha_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _save(path: Path, value: Any) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(value if isinstance(value, bytes) else _json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def load_sdk_namespaces(sdk_root: Path | None = None) -> dict[str, Any]:
    """Expose existing SDK package paths without executing their heavyweight initializers."""
    if sdk_root is None:
        roots = {
            name: Path(
                str(importlib.metadata.distribution(name.replace("_", "-")).locate_file(name))
            )
            for name in ["swegemma", "adk_eval_core"]
        }
    else:
        roots = {name: sdk_root / name for name in ["swegemma", "adk_eval_core"]}
    paths = {**roots, "swegemma.harness": roots["swegemma"] / "harness"}
    receipts = {}
    for name, path in paths.items():
        if not path.is_dir():
            raise ValueError("Existing SDK namespace path is unavailable: " + name)
        resolved = str(path.resolve())
        existing = sys.modules.get(name)
        if existing is not None:
            if list(getattr(existing, "__path__", [])) != [resolved]:
                raise ValueError("A different SDK package is already loaded: " + name)
            receipts[name] = {"path": resolved, "already_loaded": True}
            continue
        module = ModuleType(name)
        module.__package__ = name
        module.__path__ = [resolved]
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        module.__spec__.submodule_search_locations = [resolved]
        sys.modules[name] = module
        receipts[name] = {"path": resolved, "already_loaded": False, "initializer_executed": False}
    return receipts


def _load_tokenizer(path: Path) -> tuple[Any, dict[str, str]]:
    hashes = {name: _sha_file(path / name) for name in GEMMA_ASSET_SHA256}
    if hashes != GEMMA_ASSET_SHA256:
        raise ValueError(
            "Local session tokenizer assets differ from the exact node-compatible profile"
        )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return tokenizer, hashes


def _public_task(path: Path, expected_sha256: str, base_commit: str) -> dict[str, str]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Original public task packet hash changed")
    task = json.loads(raw)
    if not isinstance(task, dict) or set(task) != PUBLIC_TASK_KEYS:
        raise ValueError("Public task packet must contain only original identity, base and issue")
    if any(not isinstance(value, str) or not value.strip() for value in task.values()):
        raise ValueError("Public task fields must be nonblank original strings")
    if task["base_commit"] != base_commit or not re.fullmatch(
        r"[a-f0-9]{40}|[a-f0-9]{64}", base_commit
    ):
        raise ValueError("Explicit pinned base commit differs from the public task")
    return task


def _tool_seconds(directory: Path, expected_actions: int) -> float:
    path = directory / "tools.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
    if len(rows) != expected_actions:
        raise ValueError("Actual SDK journal does not cover every answered bridge action")
    values = [row["wall_s"] for row in rows]
    if any(
        type(value) not in (float, int) or not math.isfinite(value) or value < 0 for value in values
    ):
        raise ValueError("Actual SDK tool time is incomplete or invalid")
    return sum(values)


def run_codex_local_session(
    *,
    public_task_path: Path,
    task_packet_sha256: str,
    image_id: str,
    snapshot: Path,
    snapshot_sha256: str,
    base_commit: str,
    owner: str,
    output: Path,
    docker_host: str,
    public_policy_path: Path,
    gemma_tokenizer: Path,
    agent_run_id: str,
    sdk_root: Path | None = None,
    factory_wall_seconds: int = 1800,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Own one fresh offline SDK session; no teacher API, private patch or verifier is loaded."""
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    started = time.monotonic()
    deadline = started + factory_wall_seconds
    summary: dict[str, Any] = {
        "schema_version": "codex_observable_local_session_v1",
        "owner": owner,
        "pid": os.getpid(),
        "python_version": sys.version,
        "complete_source": False,
        "accepted": False,
        "training_qualified": False,
        "native_reasoning_captured": False,
        "native_reasoning_quota_satisfied": False,
        "codex_provider_usage_known": False,
        "actual_l4_qualified": False,
        "factory_wall_limit_s": factory_wall_seconds,
        "snapshot_extraction_profile": CODEX_EXTRACTION_PROFILE,
        "factory_deadline_scope": "No new dispatch after deadline; an already-running SDK call keeps its original 60s command limit",
    }
    cleanup: dict[str, Any] = {
        "context_stopped": False,
        "container_removed": False,
        "remaining_owned_containers": None,
    }
    sandbox = None
    container = None
    ctx = None
    server = None
    bridge = None
    tokenizer = None
    sdk_directory = output / "sdk"
    try:
        if type(factory_wall_seconds) is not int or not 1 <= factory_wall_seconds <= 1800:
            raise ValueError("Factory wall must be a bounded integer no larger than 1800 seconds")
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
            raise ValueError("Local session requires an immutable existing image ID")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", owner):
            raise ValueError("Local session requires a safe explicit owner ID")
        task = _public_task(public_task_path, task_packet_sha256, base_commit)
        if _sha_file(snapshot) != snapshot_sha256:
            raise ValueError("Pinned base snapshot hash changed")
        policy = public_policy_path.read_text()
        if not policy.strip():
            raise ValueError("Original public policy is empty")
        namespaces = load_sdk_namespaces(sdk_root)
        tokenizer, tokenizer_hashes = _load_tokenizer(gemma_tokenizer)
        limits = StudentLimits(
            context_tokens=32768,
            sequence_tokens=32768,
            generated_tokens=8192,
            tool_calls=60,
            turns=60,
            command_seconds=60,
            virtual_l4_seconds=360,
        )
        config = CollectionConfig(
            docker_host=docker_host,
            gemma_tokenizer=str(gemma_tokenizer),
            student=limits,
            teacher_seconds=factory_wall_seconds,
            teacher_tool_calls=60,
            teacher_turns=60,
            teacher_command_seconds=60,
        )
        sdk_directory.mkdir(mode=0o700)
        (output / "budgets").mkdir(mode=0o700)
        sandbox = NativeSandbox(docker_host, owner, extraction_profile=CODEX_EXTRACTION_PROFILE)
        container = sandbox.start(image_id, snapshot, base_commit, str(output))
        ctx = context(config, sandbox, container, task, sdk_directory, teacher=True)
        functions = instrument_tools(
            ctx,
            sdk_directory,
            guarded_file_tools=True,
            guarded_source_edits=True,
            guarded_arguments=True,
        )
        tools = public_tool_declarations(functions)
        journal = new_demonstration(
            task_id=task["instance_id"],
            task_packet_sha256=task_packet_sha256,
            agent_run_id=agent_run_id,
            public_prefix=public_prefix(task, policy),
            tools=tools,
        )
        _save(output / "public-task.json", public_task_path.read_bytes())
        _save(output / "declared-tools.json", tools)

        def validate_answered_action(actual_journal: dict[str, Any]) -> dict[str, Any]:
            view = demonstration_view(actual_journal)
            seconds = _tool_seconds(sdk_directory, view.actions)
            projection = project_observable_demonstration(actual_journal)
            measured = check_limits(tokenizer, projection["messages"], tools, limits, seconds)
            if time.monotonic() >= deadline:
                measured["passed"] = False
                measured["errors"].append("factory_deadline_elapsed")
            if view.submitted and (not ctx.patch_submitted or not ctx.submitted_patch):
                measured["passed"] = False
                measured["errors"].append("actual_sdk_submit_has_no_production_patch")
            report = {
                **measured,
                "projection_profile": projection["projection_profile"],
                "projected_payload_sha256": projection["projected_payload_sha256"],
                "native_reasoning_quota_satisfied": False,
                "codex_provider_usage_known": False,
            }
            _save(output / "budgets" / f"answered-{view.actions:06d}.json", report)
            return report

        with tempfile.TemporaryDirectory(prefix="cxs-", dir="/tmp") as socket_directory:
            bridge = CodexBridgeSession(
                output / "bridge",
                journal,
                functions,
                answered_action_validator=validate_answered_action,
                deadline=deadline,
            )
            socket_path = Path(socket_directory) / "sdk.sock"
            server = CodexBridgeServer(bridge, socket_path)
            ready = {
                "schema_version": "codex_observable_local_ready_v1",
                "pid": os.getpid(),
                "socket": str(socket_path),
                "container": container,
                "owner": owner,
                "image_id": image_id,
                "snapshot_extraction_profile": CODEX_EXTRACTION_PROFILE,
                "snapshot_sha256": snapshot_sha256,
                "base_commit": base_commit,
                "task_packet_sha256": task_packet_sha256,
                "public_task": task,
                "public_prefix": deepcopy(journal["public_prefix"]),
                "public_policy_sha256": _sha_file(public_policy_path),
                "tool_declarations_sha256": hashlib.sha256(_json_bytes(tools)).hexdigest(),
                "tools": tools,
                "sdk_namespaces": namespaces,
                "gemma_revision": GEMMA_REVISION,
                "gemma_asset_sha256": tokenizer_hashes,
                "student_limits": limits.model_dump(),
                "native_reasoning_quota_satisfied": False,
                "codex_provider_usage_known": False,
            }
            _save(output / "ready.json", ready)
            server.serve_forever(stop_event or threading.Event(), stop_on_terminal=True)
            server.close()
            server = None
        view = demonstration_view(bridge.journal)
        summary.update(
            task_id=task["instance_id"],
            bridge_status=bridge.status(),
            tool_wall_s=_tool_seconds(sdk_directory, view.actions),
            complete_demonstration=view.finished,
            actual_sdk_submitted=bool(ctx.patch_submitted),
            termination_reason="finished"
            if view.finished
            else bridge.status()["blocked_reason"] or "owner_stop",
        )
        if view.finished:
            encoding_review = prepare_observable_encoding_review(
                bridge.journal,
                tokenizer,
                limits,
                summary["tool_wall_s"],
                tokenizer_revision=GEMMA_REVISION,
                tokenizer_asset_sha256=tokenizer_hashes,
            )
            _save(output / "encoding-review.json", encoding_review)
            summary["encoding_technical_passed"] = encoding_review["technical_passed"]
            summary["complete_source"] = bool(
                encoding_review["technical_passed"] and ctx.patch_submitted and ctx.submitted_patch
            )
    except Exception as exc:
        summary["technical_error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if server is not None:
            try:
                server.close()
            except Exception as exc:
                cleanup["socket_error"] = {"type": type(exc).__name__, "message": str(exc)}
        if bridge is not None:
            _save(output / "demonstration-final.json", bridge.journal)
        if ctx is not None:
            patch = ctx.submitted_patch or ""
            _save(output / "candidate.patch", patch.encode())
            summary["candidate_patch_sha256"] = hashlib.sha256(patch.encode()).hexdigest()
            try:
                ctx.stop_agent_session()
                cleanup["context_stopped"] = True
            except Exception as exc:
                cleanup["context_error"] = {"type": type(exc).__name__, "message": str(exc)}
        if sandbox is not None and container is not None:
            try:
                sandbox.stop(container)
                cleanup["container_removed"] = True
                remaining = sandbox.docker(
                    "ps",
                    "-a",
                    "--filter",
                    "label=gemma4.teacher.owner=" + owner,
                    "--format",
                    "{{.ID}}",
                    timeout=30,
                )
                cleanup["remaining_owned_containers"] = (
                    remaining.stdout.splitlines() if remaining.returncode == 0 else None
                )
                cleanup["owner_query_returncode"] = remaining.returncode
            except Exception as exc:
                cleanup["container_error"] = {"type": type(exc).__name__, "message": str(exc)}
        cleanup["remaining_empty"] = cleanup["remaining_owned_containers"] == []
        summary["wall_s"] = time.monotonic() - started
        summary["cleanup"] = cleanup
        summary["complete_source"] = bool(
            summary["complete_source"]
            and cleanup["remaining_empty"]
            and cleanup["context_stopped"]
            and "socket_error" not in cleanup
            and "technical_error" not in summary
        )
        _save(output / "cleanup.json", cleanup)
        _save(output / "summary.json", summary)
    return summary
