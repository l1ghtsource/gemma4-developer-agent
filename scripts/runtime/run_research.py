import argparse
import asyncio
import fcntl
import importlib.metadata
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from scripts import ROOT
from scripts.runtime.diagnostics import create_diagnostic
from scripts.runtime.request_audit import RequestAudit
from scripts.runtime.research_state import (
    classify_result,
    frozen_dev_ids,
    next_attempt,
    observations,
    seed_candidate,
    stripped_sample,
    tree_digest,
    tree_hashes,
    verify_snapshot,
    write_json,
)
from scripts.runtime.runtime_tools import (
    HEALTH_IMAGE,
    MODEL,
    WHEEL_PROFILES,
    check_gpus,
    checked_output,
    configure_wheel_cache,
    pinned_httpbin_wheel,
    require_smoke_task,
    sha256,
    verified_dev_health,
    verified_task_wheels,
    verify_manifest,
    verify_py312_companions,
)
from scripts.runtime.sandbox_storage import enable_data_storage
from scripts.validation.summarize_eval import EvaluationRow, summarize

SAMPLING = {
    "temperature": 0.2,
    "top_p": 0.95,
    "max_output_tokens": 16384,
    "thinking_config": {"thinking_budget": 4096, "include_thoughts": True},
}
CAPS = {
    "max_model_len": 32768,
    "max_tool_calls": 50,
    "max_turns": 100,
    "max_time_minutes": 30,
    "timeout_seconds": 300,
}
CONTEXT = (
    "SKILL.md",
    "startup.md",
    "validation.md",
    "experiments.md",
    "experiment-template.md",
    "optimization.md",
    "reference.md",
)


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def preflight() -> tuple[dict[str, Any], list[dict[str, int]]]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "7":
        raise ValueError("This research runner requires CUDA_VISIBLE_DEVICES=7 and TP=1")
    gpu = check_gpus(1)
    verify_manifest(MODEL)
    verify_manifest(ROOT / "third_party/wheelhouse")
    verify_manifest(ROOT / "third_party/health-wheelhouse")
    verify_py312_companions()
    binding, _ = verified_dev_health()
    digest = checked_output("docker", "image", "inspect", HEALTH_IMAGE, "--format", "{{.Id}}")
    if digest != binding["docker_digest"]:
        raise ValueError("Docker digest differs from frozen development health")
    return binding, gpu


def populate(
    run: Path,
    ids: list[str],
    binding: dict[str, Any],
    gpu: list[dict[str, int]],
    *,
    diagnostic: bool,
    evidence: Path | None,
) -> None:
    for name in ("config", "splits", "logs", "artifacts"):
        (run / name).mkdir()
    submission = run / "config/submission"
    stripped_sample(ROOT / "data/sample_submission", submission)
    for seed in (0, 1):
        seed_candidate(submission, run / f"config/seed-{seed}/submission", seed)
    split = ROOT / "experiments/_splits/cv_v1"
    shutil.copyfile(split / "manifest.json", run / "splits/manifest.json")
    (run / "splits/eval_ids.txt").write_text("\n".join(ids) + "\n")
    shutil.copyfile(ROOT / binding["health_manifest"], run / "config/health_manifest.json")
    shutil.copyfile(ROOT / "runtime/dev_health.json", run / "config/dev_health.json")
    for relative in (
        "runtime/eval.lock",
        "runtime/health.lock",
        "runtime/eval.constraints",
        "runtime/official.constraints",
        "runtime/overrides.txt",
        "uv.lock",
        "pyproject.toml",
        "third_party/wheelhouse/download_manifest.json",
        "third_party/getting_started/source_manifest.json",
        "third_party/task-wheel-profiles-all-v1/manifest.json",
        "models/gemma-4-31b-it-qat-w4a16-ct/download_manifest.json",
    ):
        source = ROOT / relative
        if source.is_file():
            target = run / "config" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    code = [
        ROOT / "scripts/__init__.py",
        ROOT / "scripts/validation/__init__.py",
        ROOT / "scripts/validation/summarize_eval.py",
        *sorted((ROOT / "scripts/runtime").glob("*.py")),
    ]
    for source in code:
        target = run / "config" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=ROOT)
    (run / "config/working_tree.diff").write_bytes(diff)
    packages = (
        "swegemma",
        "adk-submission",
        "adk-eval-core",
        "google-adk",
        "litellm",
        "vllm",
        "torch",
        "transformers",
        "xgrammar",
        "httpx",
    )
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = sys.version
    write_json(run / "config/packages.json", versions)
    artifacts = [
        {
            "source_path": "data/sample_submission/" + path,
            "snapshot_path": "config/submission/" + path,
            "submission_path": path,
            "yaml_reference": "Official sample artifact; adapter declarations removed",
            "sha256": digest,
        }
        for path, digest in tree_hashes(submission).items()
    ]
    if evidence is not None:
        shutil.copyfile(evidence / "status.json", run / "config/compatibility.json")
    model = json.loads((MODEL / "download_manifest.json").read_text())
    input_hashes = {"config/" + k: v for k, v in tree_hashes(run / "config").items()}
    input_hashes.update({"splits/" + k: v for k, v in tree_hashes(run / "splits").items()})
    context = [
        {
            "path": "skills/gemma4-developer-agent/" + name,
            "sha256": sha256(ROOT / "skills/gemma4-developer-agent" / name),
            "purpose": "Consulted research and execution contract",
        }
        for name in CONTEXT
    ]
    context += [
        {
            "path": path,
            "sha256": sha256(ROOT / path),
            "purpose": "Consulted current project state and primary runtime sources",
        }
        for path in (
            "AGENTS.md",
            "about_task/README.md",
            "data/HARNESS_README.md",
            "experiments/README.md",
            "about_task/gpt_research/deep-research-report.md",
        )
    ]
    plan = {
        "schema_version": "runtime_diagnostic_v1" if diagnostic else "experiment_v2",
        "exp_id": None if diagnostic else run.name,
        "run_id": run.name,
        "parent_exp": None,
        "phase": "A",
        "run_type": "evaluation",
        "hypothesis": "Establish execution resolution and cost of the official untrained Gemma harness",
        "single_change": "Remove official sample adapter references and weights; otherwise retain sample",
        "split_id": "cv_v1",
        "eval_protocol": "smoke" if diagnostic else "dev",
        "dataset_sha256": sha256(ROOT / "data/tasks.jsonl"),
        "split_manifest_sha256": sha256(split / "manifest.json"),
        "task_ids_sha256": sha256(run / "splits/eval_ids.txt"),
        "health_manifest_sha256": sha256(run / "config/health_manifest.json"),
        "seeds": [0, 1],
        "planned_observations": len(ids) * 2,
        "model": "gemma-4-31b-it-qat-w4a16-ct",
        "model_revision": model["model_handle"],
        "git_commit": checked_output("git", "rev-parse", "HEAD"),
        "dirty_diff_sha256": sha256(run / "config/working_tree.diff") if diff else None,
        "candidate_sha256": tree_digest(submission),
        "solver_artifacts": artifacts,
        "research_context": context,
        "input_hashes": input_hashes,
        "candidate_trees": {
            str(p.relative_to(run)): tree_digest(p)
            for p in (
                submission,
                run / "config/seed-0/submission",
                run / "config/seed-1/submission",
            )
        },
        "source_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in code},
        "harness": {
            **versions,
            "docker_digest": binding["docker_digest"],
            "wheelhouse": "Kaggle version 28",
            "adapters_registered": [],
            "local_environment_binding": binding,
            "verifier": "Unchanged swegemma.harness.verification.verify_task",
        },
        "hardware": {
            "gpu_devices": gpu,
            "cuda_visible_devices": "7",
            "logical_device": "cuda:0",
            "gpu_count": 1,
            "tp": 1,
            "gpu_identity": checked_output(
                "nvidia-smi", "-i", "7", "--query-gpu=name,uuid", "--format=csv,noheader"
            ),
        },
        "effective_config": {
            **CAPS,
            **SAMPLING,
            "top_k": None,
            "seed_verified_at_http": evidence is not None,
            "thinking_mode_verified": evidence is not None,
            "sampling_verified_at_http": evidence is not None,
            "events_compaction": {
                "compaction_interval": 15,
                "overlap_size": 2,
                "token_threshold": 14336,
                "event_retention_size": 5,
            },
            "context_cache": {"min_tokens": 2048, "ttl_seconds": 1800, "cache_intervals": 10},
            "sandbox_storage": "isolated /data bind mounts",
            "httpbin_policy": "Exact base plugin pin on Requests; excluded elsewhere",
        },
        "compatibility_evidence": str(evidence) if evidence else None,
        "selection_rule": "Baseline only after every planned task x seed observation exists",
        "stop_conditions": "Abort on serving failure, input drift or HTTP sampling mismatch; retain completed rows",
        "search_budget": None,
        "l4_replay_gate": "pending; H200 TP=1 is not L4 parity",
        "registered_at_utc": timestamp(),
    }
    write_json(run / "run.json", plan, exclusive=True)
    write_json(
        run / "status.json" if diagnostic else run / "metrics.json",
        {
            "schema_version": plan["schema_version"],
            "exp_id": plan["exp_id"],
            "status": "planned",
            "incomplete": True,
            "derived": None,
            "decision": "pending",
            "started_at_utc": None,
            "finished_at_utc": None,
            "paired_comparison": None,
            "stage1_replay": {
                "startup_s": None,
                "overhead_s": None,
                "reserve_s": None,
                "total_s": None,
            },
        },
    )


def register_baseline(evidence: Path) -> Path:
    proof = json.loads((evidence / "status.json").read_text())
    if proof.get("status") != "done" or not proof.get("compatibility_passed"):
        raise ValueError("Baseline requires completed TP=1 tool/HTTP compatibility evidence")
    binding, gpu = preflight()
    if sha256(ROOT / "runtime/dev_health.json") != sha256(evidence / "config/dev_health.json"):
        raise ValueError("Compatibility health binding changed")
    now = datetime.now(UTC)
    index = 1
    while (run := ROOT / "experiments" / f"{now:%Y-%m-%d}_{index:03d}_official-no-lora").exists():
        index += 1
    run.mkdir()
    populate(run, frozen_dev_ids(ROOT), binding, gpu, diagnostic=False, evidence=evidence)
    if tree_digest(run / "config/submission") != tree_digest(evidence / "config/submission"):
        raise ValueError("Baseline candidate differs from compatibility candidate")
    template = (ROOT / "skills/gemma4-developer-agent/experiment-template.md").read_text()
    template = template.replace("{{EXP_ID}}", run.name).replace(
        "{{TITLE}}", "Official harness without adapters"
    )
    template += (
        "\nRegistration: see immutable [run.json](run.json). All 75 frozen dev tasks, seeds 0 then 1; "
        "150 observations planned. Official sample prompts/tools/sampling; only adapter declarations "
        "and weights removed. Budgets: 50 tools, 100 turns, 30 minutes, 300 seconds per command, "
        "32768 context. Physical GPU 7, logical cuda:0, TP=1. PASS uses the unchanged verifier. "
        "Primary denominator includes every planned observation. Frozen healthy-only is secondary. "
        "No quality or runtime result exists at registration; L4 and external gates remain pending.\n"
    )
    (run / "experiment.md").write_text(template)
    path = ROOT / "experiments/README.md"
    text = path.read_text().replace(
        "No research experiments have run yet. Add a planned row when a baseline or method\ncomparison starts; update that row with its completed metrics and decision.",
        "Registered research evaluations are listed below. Partial runs cannot establish gains.",
    )
    text += (
        f"\n| Experiment | Protocol | Observations | Status | Decision |\n|---|---|---:|---|---|\n"
        f"| [{run.name}]({run.name}/experiment.md) | cv_v1 dev, seeds 0/1 | 0/150 | planned | pending |\n"
    )
    path.write_text(text)
    return run


def rebuild_rows(run: Path, ids: list[str], seeds: list[int]) -> list[dict[str, Any]]:
    rows = observations(run, ids, seeds)
    temporary = run / "per_task.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temporary.replace(run / "per_task.jsonl")
    return rows


async def evaluate_observation(
    run: Path, task: Any, seed: int, models: Any, audit: RequestAudit
) -> dict[str, Any]:
    from google.adk.agents.context_cache_config import (  # ty: ignore[unresolved-import]
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from swegemma.config import EvalConfig  # ty: ignore[unresolved-import]
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]
    from swegemma.results import append_task_result  # ty: ignore[unresolved-import]

    directory = run / f"artifacts/seed-{seed}" / task.instance_id
    attempt = next_attempt(directory)
    wheels, fingerprint = verified_task_wheels(task.instance_id, WHEEL_PROFILES)
    configure_wheel_cache(fingerprint)
    audit.activate(attempt / "http_requests.jsonl", seed)
    config = EvalConfig(
        tasks_path=run / "artifacts/evaluator_tasks.jsonl",
        snapshots_dir=ROOT / "data/snapshots",
        results_dir=attempt / "evaluator",
        submission_dir=run / f"config/seed-{seed}/submission",
        models=models,
        image=HEALTH_IMAGE,
        sandbox="docker",
        wheels_dir=wheels,
        graph_dir=str(ROOT / "data/graphs"),
        embeddings_dir=str(ROOT / "data/embeddings"),
        timeout_seconds=300,
        max_time_minutes=30,
        max_tool_calls=50,
        max_turns=100,
        display_mode="quiet",
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
    )
    evaluator = Evaluator(config)
    enable_data_storage(
        evaluator.sandbox,
        exclude_httpbin_extras=task.repo != "psf/requests",
        httpbin_wheel=pinned_httpbin_wheel(task.instance_id, WHEEL_PROFILES),
    )
    context = SwegemmaContext(
        docker_manager=evaluator.sandbox,
        container_id="",
        problem_statement=task.problem_statement,
        hints_text=task.hints_text or "",
        task=task,
        repo=task.repo,
        graph_dir=config.graph_dir,
        embeddings_dir=config.embeddings_dir,
        budget=config.budget,
        harness=config.harness,
    )
    handler = logging.FileHandler(attempt / "execution.log")
    logging.getLogger().addHandler(handler)
    write_json(
        attempt / "started.json",
        {
            "instance_id": task.instance_id,
            "seed": seed,
            "started_at_utc": timestamp(),
            "pid": os.getpid(),
        },
        exclusive=True,
    )
    start = time.perf_counter()
    phase = {"phase1_wall_s": 0.0}
    original = evaluator._run_agent_sandbox

    async def timed_agent(*args: Any, **kwargs: Any) -> Any:
        phase_start = time.perf_counter()
        try:
            return await original(*args, **kwargs)
        finally:
            phase["phase1_wall_s"] = time.perf_counter() - phase_start

    evaluator._run_agent_sandbox = timed_agent
    exception = None
    try:
        result = await evaluator.evaluate_task(task, context=context)
        raw = result.model_dump(mode="json", exclude={"trace"})
        write_json(attempt / "result.json", raw, exclusive=True)
        append_task_result(result, config.results_dir, [result])
    except Exception as error:
        logging.exception("Observation execution failed")
        exception = f"{type(error).__name__}: {error}"
        raw = {
            "resolved": False,
            "agent_patch": "",
            "test_output": "",
            "test_exit_code": -1,
            "error_message": exception,
            "tool_calls": context.tool_calls_used,
        }
        write_json(attempt / "exception.json", raw, exclusive=True)
    finally:
        elapsed = time.perf_counter() - start
        try:
            evaluator.sandbox.cleanup_all()
        finally:
            evaluator.sandbox.client.close()
            logging.getLogger().removeHandler(handler)
            handler.close()
    agent_s = context.agent_elapsed_seconds if context.agent_start_time is not None else 0.0
    setup_s = (
        max(0.0, context.agent_start_time - start)
        if context.agent_start_time is not None
        else phase["phase1_wall_s"]
    )
    outcome, bucket = classify_result(raw)
    health = json.loads((run / "config/health_manifest.json").read_text())["tasks"][
        task.instance_id
    ]
    row = {
        "instance_id": task.instance_id,
        "repo": task.repo,
        "base_commit": task.base_commit,
        "seed": seed,
        "resolved": bool(raw["resolved"]),
        "outcome": outcome,
        "env_healthy": health["env_healthy"],
        "agent_wall_s": agent_s,
        "setup_wall_s": setup_s,
        "verification_wall_s": max(0.0, elapsed - phase["phase1_wall_s"]),
        "phase1_overhead_s": max(0.0, phase["phase1_wall_s"] - agent_s - setup_s),
        "total_wall_s": elapsed,
        "n_tool_calls": raw.get("tool_calls", 0),
        "input_tokens": raw.get("input_tokens"),
        "output_tokens": raw.get("output_tokens"),
        "max_context_tokens": None,
        "failure_bucket": bucket,
        "error": raw.get("error_message"),
        "loop_events": None,
        "recovery_opportunities": None,
        "successful_recoveries": None,
        "patch_survived": bool(raw.get("agent_patch")) if raw.get("error_message") else None,
        "log_path": str((attempt / "execution.log").relative_to(run)),
        "evaluator_result_path": str(
            (attempt / ("exception.json" if exception else "result.json")).relative_to(run)
        ),
        "http_request_count": audit.requests,
        "http_sampling_errors": list(audit.errors),
        "finished_at_utc": timestamp(),
        "attempt": attempt.name,
    }
    write_json(directory / "observation.json", row, exclusive=True)
    return row


def execute(run: Path, *, port: int, audit_port: int) -> None:
    litellm = importlib.import_module("litellm")
    from adk_submission import (  # ty: ignore[unresolved-import]
        VllmConfig,
        VllmServer,
        discover_adapters,
    )
    from swegemma.models import load_tasks  # ty: ignore[unresolved-import]
    from swegemma.models.discovery import (  # ty: ignore[unresolved-import]
        validate_single_declared_model,
    )

    plan = verify_snapshot(run)
    diagnostic = plan["schema_version"] == "runtime_diagnostic_v1"
    status_path = run / ("status.json" if diagnostic else "metrics.json")
    ids = (run / "splits/eval_ids.txt").read_text().splitlines()
    rows = rebuild_rows(run, ids, plan["seeds"])
    if len(rows) == plan["planned_observations"]:
        print("All planned observations already exist; no inference launched.")
        return
    preflight()
    for relative, digest in plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"Runner source changed since registration: {relative}")
    for number in (port, audit_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", number))
    submission = run / "config/submission"
    adapters = discover_adapters(str(submission))
    if (submission / "adapters").exists() or adapters.adapters:
        raise ValueError("No adapter assets are permitted in this baseline")
    alias = validate_single_declared_model(submission)
    # Explicit environment defaults match the official notebook's serving lifecycle.
    defaults = {
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "TRANSFORMERS_NO_TF": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_NO_USAGE_STATS": "1",
        "OTEL_SDK_DISABLED": "true",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    vars(litellm)["drop_params"] = True
    session = run / "logs" / f"session-{datetime.now(UTC):%Y%m%dT%H%M%S%f}"
    session.mkdir()
    server = VllmServer(
        VllmConfig(
            model=str(MODEL),
            host="127.0.0.1",
            port=port,
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            max_model_len=32768,
            dtype="bfloat16",
            gpu_memory_utilization=0.90,
            enable_auto_tool_choice=True,
            enable_lora=True,
            max_loras=8,
            max_lora_rank=128,
            tensor_parallel_size=1,
            startup_timeout=1200,
        ),
        adapter_manifest=adapters,
    )
    server.log_path = str(session / "vllm.log")
    audit = RequestAudit(audit_port, f"http://127.0.0.1:{port}")
    status = json.loads(status_path.read_text())
    status.update(status="running", incomplete=True, pid=os.getpid(), current_observation=None)
    status["started_at_utc"] = status.get("started_at_utc") or timestamp()
    write_json(status_path, status)
    # Load only dev rows; labels remain host-side evaluator inputs, outside solver artifacts.
    selected = []
    with (ROOT / "data/tasks.jsonl").open() as stream:
        for line in stream:
            if json.loads(line)["instance_id"] in ids:
                selected.append(line)
    task_file = run / "artifacts/evaluator_tasks.jsonl"
    if not task_file.exists():
        with task_file.open("x") as stream:
            stream.writelines(selected)
    tasks = {task.instance_id: task for task in load_tasks(task_file)}
    startup = time.perf_counter()
    try:
        server.start()
        startup_s = time.perf_counter() - startup
        audit.start()
        # Official registry construction, routed through an observer that forwards unchanged bytes.
        original_port = server.config.port
        server.config.port = audit_port
        try:
            models = server.create_model_registry(
                aliases=[alias], model_prefix="openai/", api_key="EMPTY"
            )
        finally:
            server.config.port = original_port
        write_json(
            session / "serving.json",
            {
                "startup_s": startup_s,
                "gpu_mapping": "7 -> cuda:0",
                "tp": 1,
                "adapters": [],
                "server_pid": server.process.pid,
            },
        )
        seen = {(row["instance_id"], row["seed"]) for row in rows}
        for seed in plan["seeds"]:
            for iid in ids:
                if (iid, seed) in seen:
                    continue
                status["current_observation"] = {"instance_id": iid, "seed": seed}
                write_json(status_path, status)
                row = asyncio.run(evaluate_observation(run, tasks[iid], seed, models, audit))
                rows = rebuild_rows(run, ids, plan["seeds"])
                status["progress"] = {
                    "completed": len(rows),
                    "planned": plan["planned_observations"],
                    "observed_passes": sum(r["resolved"] for r in rows),
                    "partial": True,
                }
                write_json(status_path, status)
                print(
                    json.dumps(
                        {
                            "instance_id": iid,
                            "seed": seed,
                            "outcome": row["outcome"],
                            "completed": len(rows),
                            "planned": plan["planned_observations"],
                        }
                    ),
                    flush=True,
                )
                if audit.errors:
                    raise ValueError("Effective HTTP sampling failed; experiment invalid")
                if server.process.poll() is not None:
                    raise RuntimeError("Inference server exited; completed observations retained")
        health = json.loads((run / "config/health_manifest.json").read_text())
        derived = summarize(
            cast(list[EvaluationRow], rows), ids, plan["seeds"], ["encode/httpx"], health
        )
        status.update(
            status="done",
            incomplete=False,
            derived=derived,
            decision="inconclusive" if diagnostic else "baseline",
            current_observation=None,
            finished_at_utc=timestamp(),
        )
        if diagnostic:
            status["compatibility_passed"] = all(
                row["http_request_count"] > 0
                and not row["http_sampling_errors"]
                and row["n_tool_calls"] > 0
                for row in rows
            )
        else:
            write_json(run / "derived_metrics.json", derived, exclusive=True)
            status["decision_reason"] = (
                "Complete official no-adapter baseline; no comparison gain claimed"
            )
    except BaseException as error:
        status.update(
            status="invalid" if audit.errors else "aborted",
            incomplete=True,
            error=f"{type(error).__name__}: {error}",
            decision="inconclusive",
            finished_at_utc=timestamp(),
        )
        raise
    finally:
        write_json(status_path, status)
        if audit.thread.is_alive():
            audit.stop()
        else:
            audit.server.server_close()
        server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Probe, register and resume sequential frozen dev research."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="Record TP=1 official no-adapter smoke in .runtime only")
    probe.add_argument("--task-id", default="httpx_3672")
    register = sub.add_parser("register-baseline")
    register.add_argument("--compatibility", type=Path, required=True)
    resume = sub.add_parser("run")
    resume.add_argument("--experiment", type=Path, required=True)
    for command in (probe, resume):
        command.add_argument("--port", type=int, default=8077)
        command.add_argument("--audit-port", type=int, default=8078)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "register-baseline":
        print(register_baseline(args.compatibility.resolve()))
        return
    if args.command == "probe":
        require_smoke_task(args.task_id)
        binding, gpu = preflight()
        run = create_diagnostic("research-compatibility")
        populate(run, [args.task_id], binding, gpu, diagnostic=True, evidence=None)
        print(f"Diagnostic: {run}", flush=True)
    else:
        run = args.experiment.resolve()
        if not run.is_relative_to(ROOT / "experiments"):
            raise ValueError("Research run must be a registered experiment under this checkout")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{3}_[a-z0-9-]+", run.name):
            raise ValueError("Invalid experiment directory")
    with (run / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(run, port=args.port, audit_port=args.audit_port)


if __name__ == "__main__":
    main()
