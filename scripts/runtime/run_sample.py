import argparse
import asyncio
import hashlib
import json
import logging
import os
import shutil
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.runtime.runtime_tools import (
    HEALTH_IMAGE,
    IMAGE,
    MODEL,
    ROOT,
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


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def register(args: argparse.Namespace, gpu_info: list[dict[str, int]]) -> Path:
    now = datetime.now(UTC)
    exp_id = args.exp_id or f"{now:%Y-%m-%d}_001_sample-smoke-{now:%H%M%S}"
    if Path(exp_id).name != exp_id or not exp_id.startswith(f"{now:%Y-%m-%d}_"):
        raise ValueError("exp_id must be a single directory name with today's UTC date prefix")
    run = ROOT / "experiments" / exp_id
    run.mkdir()
    for name in ("config", "splits", "logs", "artifacts"):
        (run / name).mkdir()
    shutil.copytree(args.submission, run / "config/submission")
    for source in (
        "scripts/__init__.py",
        "scripts/runtime/__init__.py",
        "scripts/runtime/run_sample.py",
        "scripts/runtime/runtime_tools.py",
        "scripts/runtime/sandbox_storage.py",
    ):
        target = run / "config" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    split = ROOT / "experiments/_splits/cv_v1"
    shutil.copyfile(split / "manifest.json", run / "splits/manifest.json")
    ids = run / "splits/eval_ids.txt"
    ids.write_text(args.task_id + "\n")
    candidate = [
        {
            "source_path": str(args.submission / p.relative_to(run / "config/submission")),
            "snapshot_path": str(p.relative_to(run)),
            "submission_path": str(p.relative_to(run / "config/submission")),
            "yaml_reference": "Official sample packaged artifact; effective loading unverified",
            "sha256": sha256(p),
        }
        for p in sorted((run / "config/submission").rglob("*"))
        if p.is_file()
    ]
    write_json(run / "config/submission_manifest.json", candidate)
    for source in ("runtime/eval.lock", "third_party/wheelhouse/download_manifest.json"):
        shutil.copyfile(ROOT / source, run / "config" / Path(source).name)
    if getattr(args, "wheel_profiles", None):
        shutil.copyfile(
            args.wheel_profiles / "manifest.json", run / "config/task_wheel_profiles.json"
        )
        for source in (
            "runtime/health.lock",
            "runtime/Dockerfile.health",
            "runtime/Dockerfile.health-py312",
            "third_party/health-py312-wheelhouse/download_manifest.json",
            "third_party/health-wheelhouse/download_manifest.json",
        ):
            target = run / "config" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, target)
    if getattr(args, "health_manifest", None):
        shutil.copyfile(args.health_manifest, run / "config/health_manifest.json")
        shutil.copyfile(
            ROOT / "runtime/dev_health.json", run / "config/development_health_binding.json"
        )
    model = json.loads((args.model / "download_manifest.json").read_text())
    write_json(run / "config/model_manifest.json", model)
    diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=ROOT)
    (run / "config/working_tree.diff").write_bytes(diff)
    # Newly authored files are captured by the explicit source snapshots above.
    context = []
    for source in ("validation.md", "experiments.md", "startup.md"):
        path = ROOT / "skills/gemma4-developer-agent" / source
        context.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
    plan = {
        "schema_version": "experiment_v2",
        "exp_id": exp_id,
        "parent_exp": None,
        "phase": "A",
        "run_type": "compatibility",
        "hypothesis": "Official sample can serve and execute under the pinned Linux runtime",
        "single_change": "Initial sample/runtime compatibility probe; bundled infrastructure",
        "split_id": "cv_v1",
        "eval_protocol": "smoke",
        "dataset_sha256": sha256(ROOT / "data/tasks.jsonl"),
        "split_manifest_sha256": sha256(split / "manifest.json"),
        "task_ids_sha256": sha256(ids),
        "health_manifest_sha256": sha256(run / "config/health_manifest.json")
        if getattr(args, "health_manifest", None)
        else None,
        "health_manifest_reason": "Frozen development environment evidence; compatibility only"
        if getattr(args, "health_manifest", None)
        else "Stock compatibility probe without a matching health manifest",
        "seeds": [0],
        "seed_verified_at_http": False,
        "model": "gemma-4-31b-it-qat-w4a16-ct",
        "model_revision": model["model_handle"],
        "git_commit": checked_output("git", "rev-parse", "HEAD"),
        "dirty_diff_sha256": sha256(run / "config/working_tree.diff") if diff else None,
        "config_hashes": {
            str(p.relative_to(run)): sha256(p)
            for p in sorted((run / "config").rglob("*"))
            if p.is_file()
        },
        "candidate_sha256": sha256(run / "config/submission_manifest.json"),
        "research_context": context,
        "solver_artifacts": candidate,
        "harness": {
            "wheelhouse_manifest_sha256": sha256(run / "config/download_manifest.json"),
            "eval_lock_sha256": sha256(run / "config/eval.lock"),
            "docker_digest": checked_output(
                "docker", "image", "inspect", args.image, "--format", "{{.Id}}"
            ),
            "wheel_profile_fingerprint": getattr(args, "wheel_fingerprint", None),
            "wheels_directory": str(getattr(args, "wheels_dir", ROOT / "data/wheels")),
            "local_dependency_supplement": bool(getattr(args, "wheel_profiles", None)),
        },
        "hardware": {"gpu_devices": gpu_info, "tp": args.tp},
        "effective_config": {
            "max_model_len": 32768,
            "max_tool_calls": args.max_tool_calls,
            "max_time_minutes": args.max_time_minutes,
            "max_turns": 100,
            "timeout_seconds": 300,
            "sampling_source": "config/submission/configs/sampling.yaml",
            "sampling_verified_at_http": False,
            "thinking_mode_verified": False,
            "sandbox_storage": "isolated /data bind mounts",
            "isolate_httpbin_extras": not args.stock_environment,
        },
        "selection_rule": "Infrastructure diagnostic only; cannot promote a candidate or claim gains",
        "registered_at_utc": now.isoformat(),
    }
    write_json(run / "run.json", plan)
    write_json(
        run / "metrics.json",
        {
            "schema_version": "experiment_v2",
            "status": "planned",
            "derived": None,
            "decision": "pending",
            "incomplete": True,
        },
    )
    (run / "experiment.md").write_text(
        f"# {exp_id}\n\nRegistered compatibility probe; see run.json for exact inputs.\n\n"
        "One frozen dev smoke task, official sample with bundled adapters retained. "
        "Effective HTTP sampling and LoRA effects are not established. "
        "This run cannot establish a baseline or solve-rate improvement.\n"
    )
    index = ROOT / "experiments/README.md"
    index.write_text(
        index.read_text().replace(
            "No model inference or task evaluation has run yet.",
            "Registered compatibility work is listed below; no model baseline has run yet.",
        )
        + f"\n- [{exp_id}]({exp_id}/experiment.md): registered sample compatibility; see metrics.json for lifecycle.\n"
    )
    return run


def execute(args: argparse.Namespace, run: Path) -> None:
    # These dependencies exist only in the isolated Linux evaluator environment.
    import litellm  # ty: ignore[unresolved-import]
    from adk_submission import (  # ty: ignore[unresolved-import]
        VllmConfig,
        VllmServer,
        discover_adapters,
    )
    from google.adk.agents.context_cache_config import (  # ty: ignore[unresolved-import]
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from swegemma.config import (  # ty: ignore[unresolved-import]
        ALLOWED_ADAPTER_EXTENSIONS,
        EvalConfig,
    )
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]
    from swegemma.models import load_tasks  # ty: ignore[unresolved-import]
    from swegemma.models.discovery import (  # ty: ignore[unresolved-import]
        validate_single_declared_model,
    )

    submission = run / "config/submission"
    adapters = discover_adapters(str(submission), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    model_alias = validate_single_declared_model(submission)
    litellm.drop_params = True
    server = VllmServer(
        VllmConfig(
            model=str(args.model.resolve()),
            host="127.0.0.1",
            port=args.port,
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            max_model_len=32768,
            dtype="bfloat16",
            gpu_memory_utilization=0.90,
            enable_auto_tool_choice=True,
            enable_lora=True,
            max_loras=8,
            max_lora_rank=128,
            tensor_parallel_size=args.tp,
            startup_timeout=1200,
        ),
        adapter_manifest=adapters,
    )
    # Persist vLLM stdout even when the official server removes its temporary log.
    server.log_path = str(run / "logs/vllm-live.log")
    try:
        server.start()
        models = server.create_model_registry(
            aliases=[model_alias], model_prefix="openai/", api_key="EMPTY"
        )
        config = EvalConfig(
            tasks_path=ROOT / "data/tasks.jsonl",
            snapshots_dir=ROOT / "data/snapshots",
            results_dir=run / "artifacts/evaluator",
            submission_dir=submission,
            models=models,
            image=args.image,
            sandbox="docker",
            wheels_dir=args.wheels_dir,
            graph_dir=str(ROOT / "data/graphs"),
            embeddings_dir=str(ROOT / "data/embeddings"),
            timeout_seconds=300,
            max_time_minutes=args.max_time_minutes,
            max_tool_calls=args.max_tool_calls,
            max_turns=100,
            adapter_manifest=adapters,
            display_mode="quiet",
            context_cache_config=ContextCacheConfig(
                min_tokens=2048, ttl_seconds=1800, cache_intervals=10
            ),
            events_compaction_config=EventsCompactionConfig(
                compaction_interval=15,
                overlap_size=2,
                token_threshold=14336,
                event_retention_size=5,
            ),
        )
        # Load only the selected dev record; the evaluator keeps gold/test fields private.
        task_file = run / "config/evaluator_task.jsonl"
        with (ROOT / "data/tasks.jsonl").open() as stream:
            selected = [
                line for line in stream if json.loads(line).get("instance_id") == args.task_id
            ]
        if len(selected) != 1:
            raise ValueError("Expected exactly one selected dev task")
        task_file.write_text(selected[0])
        task = load_tasks(task_file)[0]
        evaluator = Evaluator(config)
        enable_data_storage(
            evaluator.sandbox,
            exclude_httpbin_extras=not args.stock_environment and task.repo != "psf/requests",
            httpbin_wheel=pinned_httpbin_wheel(task.instance_id, args.wheel_profiles)
            if args.wheel_profiles
            else None,
        )
        try:
            result = asyncio.run(evaluator.evaluate_task(task))
        finally:
            evaluator.sandbox.cleanup_all()
            evaluator.sandbox.client.close()
        write_json(run / "artifacts/result.json", result.model_dump(mode="json", exclude={"trace"}))
        (run / "probes.jsonl").write_text(
            json.dumps(
                {
                    "instance_id": args.task_id,
                    "seed": 0,
                    "resolved": result.resolved,
                    "error": result.error,
                    "tool_calls": result.tool_calls,
                    "duration_seconds": result.duration_seconds,
                }
            )
            + "\n"
        )
    finally:
        live = Path(server.log_path)
        if live.exists():
            shutil.copyfile(live, run / "logs/vllm.log")
        server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register and run one prechecked dev sample smoke."
    )
    parser.add_argument("--task-id", default="httpx_3672")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--submission", type=Path, default=ROOT / "data/sample_submission")
    parser.add_argument("--image", default=HEALTH_IMAGE)
    parser.add_argument("--wheel-profiles", type=Path, default=WHEEL_PROFILES)
    parser.add_argument("--stock-environment", action="store_true")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-tool-calls", type=int, default=50)
    parser.add_argument("--max-time-minutes", type=int, default=30)
    parser.add_argument("--exp-id")
    args = parser.parse_args()
    require_smoke_task(args.task_id)
    verify_manifest(args.model)
    verify_manifest(ROOT / "third_party/wheelhouse")
    if args.stock_environment:
        args.image = IMAGE
        args.wheel_profiles = None
        args.wheels_dir = ROOT / "data/wheels"
        configure_wheel_cache(hashlib.sha256(b"stock-v28").hexdigest())
    else:
        verify_manifest(ROOT / "third_party/health-wheelhouse")
        verify_py312_companions()
        record, health = verified_dev_health()
        if (
            checked_output("docker", "image", "inspect", args.image, "--format", "{{.Id}}")
            != record["docker_digest"]
        ):
            raise ValueError("Docker image differs from the measured development environment")
        if not health["tasks"][args.task_id]["env_healthy"]:
            raise ValueError(
                "Choose a prechecked functional smoke task; diagnose health without a GPU first"
            )
        if (
            sha256(args.wheel_profiles / "manifest.json")
            != record["input_hashes"][str(WHEEL_PROFILES.relative_to(ROOT) / "manifest.json")]
        ):
            raise ValueError("Wheel profiles differ from the measured development environment")
        args.health_manifest = ROOT / record["health_manifest"]
        args.wheels_dir, args.wheel_fingerprint = verified_task_wheels(
            args.task_id, args.wheel_profiles
        )
        configure_wheel_cache(args.wheel_fingerprint)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    gpu_info = check_gpus(args.tp)
    run = register(args, gpu_info)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(run / "logs/launcher.log"), logging.StreamHandler()],
    )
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
    metrics: dict[str, Any] = {
        "schema_version": "experiment_v2",
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "derived": None,
        "decision": "pending",
        "incomplete": True,
    }
    write_json(run / "metrics.json", metrics)
    try:
        execute(args, run)
    except BaseException as error:
        metrics.update(status="aborted", error=f"{type(error).__name__}: {error}")
        logging.exception("Sample compatibility probe aborted")
        raise
    else:
        metrics.update(
            status="done",
            incomplete=False,
            decision="inconclusive",
            decision_reason="Compatibility observation only; health/sampling/adapter gates remain open",
        )
    finally:
        metrics["finished_at_utc"] = datetime.now(UTC).isoformat()
        write_json(run / "metrics.json", metrics)
        print(f"Run artifacts: {run}")


if __name__ == "__main__":
    main()
