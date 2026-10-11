import asyncio
import importlib.metadata
import inspect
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

import httpx

from gemma4_agent.evaluation.sampling import thinking_route
from scripts import ROOT
from scripts.runtime.request_audit import RequestAudit
from scripts.runtime.research_state import (
    classify_result,
    frozen_dev_ids,
    next_attempt,
    observations,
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
    sha256,
    verified_dev_health,
    verified_task_wheels,
    verify_manifest,
    verify_py312_companions,
)
from scripts.runtime.sandbox_storage import enable_data_storage
from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay
from scripts.runtime.submission_settings import sample_settings
from scripts.validation.summarize_eval import EvaluationRow, summarize

MODEL_CONTEXT = 32768
CONTEXT = (
    "SKILL.md",
    "startup.md",
    "validation.md",
    "experiments.md",
    "experiment-template.md",
    "optimization.md",
    "reference.md",
)
LOCAL_DISTRIBUTED_ENV = {
    "GLOO_SOCKET_IFNAME": "lo",
    "NCCL_SOCKET_IFNAME": "lo",
    "VLLM_HOST_IP": "127.0.0.1",
}


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def official_compaction(sampling: dict[str, Any] | None = None) -> dict[str, Any]:
    from google.adk.apps.llm_event_summarizer import (  # ty: ignore[unresolved-import]
        LlmEventSummarizer,
    )

    template = LlmEventSummarizer._DEFAULT_PROMPT_TEMPLATE
    generation = json.loads((MODEL / "generation_config.json").read_text())
    thinking = {"thinking_budget": 4096} | (sampling.get("thinking_config", {}) if sampling else {})
    enabled, provider_budget = thinking_route(thinking)
    return {
        "type": "google.adk.apps.llm_event_summarizer.LlmEventSummarizer",
        "source_sha256": sha256(Path(inspect.getfile(LlmEventSummarizer))),
        "prompt_template": template,
        "http_prompt_prefix": template.split("{conversation_history}")[0],
        "sampling": {
            "temperature": None,
            "top_p": None,
            "top_k": sampling.get("top_k") if sampling else None,
            "max_output_tokens": None,
            "seed": "Unchanged sample policy; HTTP seed unspecified",
            "thinking_token_budget": (
                0 if enabled is False and thinking.get("thinking_budget") == 0 else provider_budget
            ),
            "enable_thinking": enabled,
        },
        "omitted_sampling_policy": "ADK omits standard generation fields; top_k can persist in the candidate model route's provider kwargs",
        "resolved_generation_defaults": {
            key: generation[key] for key in ("temperature", "top_p", "top_k")
        },
        "output_limit_policy": "Unspecified; unchanged vLLM remaining-context limit",
    }


def preflight() -> tuple[dict[str, Any], list[dict[str, int]]]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"4", "5", "6", "7"}:
        raise ValueError("This research runner requires one authorized GPU in 4,5,6,7 and TP=1")
    os.environ.update(LOCAL_DISTRIBUTED_ENV)
    gpu = check_gpus(1)
    verified_serving_overlay()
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
    submission_source: Path,
    candidate_label: str,
    registration: dict[str, Any] | None = None,
) -> None:
    for name in ("config", "splits", "logs", "artifacts"):
        (run / name).mkdir()
    submission = run / "config/submission"
    shutil.copytree(submission_source, submission, ignore=shutil.ignore_patterns("__pycache__"))
    if tree_digest(submission) != tree_digest(submission_source):
        raise ValueError("Candidate snapshot must be byte-identical to its declared source")
    settings = sample_settings(submission)
    source_relative = str(submission_source.relative_to(ROOT))
    declared_adapters = adapter_names(submission)
    provenance = submission_source.parent / "candidate_source.json"
    if provenance.is_file():
        shutil.copyfile(provenance, run / "config/candidate_source.json")
    upstream = submission_source.parent / "upstream"
    if upstream.is_dir():
        shutil.copytree(upstream, run / "config/upstream")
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
        "models/gemma-4-31b-it-qat-w4a16-ct/generation_config.json",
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
        ROOT / "src/gemma4_agent/__init__.py",
        *sorted((ROOT / "scripts/runtime").glob("*.py")),
        *sorted((ROOT / "src/gemma4_agent/evaluation").glob("*.py")),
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
        "fastapi",
        "starlette",
        "prometheus-fastapi-instrumentator",
    )
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = sys.version
    write_json(run / "config/packages.json", versions)
    artifacts = [
        {
            "source_path": source_relative + "/" + path,
            "snapshot_path": "config/submission/" + path,
            "submission_path": path,
            "yaml_reference": "Unmodified declared candidate artifact",
            "sha256": digest,
        }
        for path, digest in tree_hashes(submission).items()
    ]
    if evidence is not None:
        shutil.copyfile(evidence / "status.json", run / "config/compatibility.json")
        shutil.copyfile(
            evidence / "runtime_loading.json", run / "config/compatibility_loading.json"
        )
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
        "hypothesis": f"Measure execution resolution and cost of the {candidate_label} baseline",
        "single_change": "Establish the user-selected baseline; retain the declared candidate's prompts, YAML, sampling and adapter policy",
        "candidate_label": candidate_label,
        "candidate_source": source_relative,
        "split_id": "cv_v1",
        "eval_protocol": "smoke" if diagnostic else "dev",
        "dataset_sha256": sha256(ROOT / "data/tasks.jsonl"),
        "split_manifest_sha256": sha256(split / "manifest.json"),
        "task_ids_sha256": sha256(run / "splits/eval_ids.txt"),
        "health_manifest_sha256": sha256(run / "config/health_manifest.json"),
        "seeds": [],
        "replicates": [0],
        "observation_key": "replicate_id",
        "effective_http_seed": settings.sampling.get("seed"),
        "planned_observations": len(ids),
        "model": "gemma-4-31b-it-qat-w4a16-ct",
        "model_revision": model["model_handle"],
        "git_commit": checked_output("git", "rev-parse", "HEAD"),
        "dirty_diff_sha256": sha256(run / "config/working_tree.diff") if diff else None,
        "candidate_sha256": tree_digest(submission),
        "solver_artifacts": artifacts,
        "research_context": context,
        "input_hashes": input_hashes,
        "candidate_trees": {"config/submission": tree_digest(submission)},
        "source_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in code},
        "harness": {
            **versions,
            "docker_digest": binding["docker_digest"],
            "wheelhouse": "Kaggle version 28",
            "adapters_registered": declared_adapters,
            "local_environment_binding": binding,
            "verifier": "Unchanged swegemma.harness.verification.verify_task",
            "serving_overlay": verified_serving_overlay()[1],
        },
        "hardware": {
            "gpu_devices": gpu,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "7"),
            "logical_device": "cuda:0",
            "gpu_count": 1,
            "tp": 1,
            "local_distributed_environment": LOCAL_DISTRIBUTED_ENV,
            "gpu_identity": checked_output(
                "nvidia-smi",
                "-i",
                os.environ.get("CUDA_VISIBLE_DEVICES", "7"),
                "--query-gpu=name,uuid",
                "--format=csv,noheader",
            ),
        },
        "effective_config": {
            "max_model_len": MODEL_CONTEXT,
            **settings.budgets,
            **settings.sampling,
            "requested_sampling": settings.sampling,
            "model_default_top_k": json.loads((MODEL / "generation_config.json").read_text())[
                "top_k"
            ],
            "http_top_k": None,
            "seed_verified_at_http": False,
            "unmodified_seed_policy_verified_at_http": evidence is not None,
            "thinking_mode_verified": evidence is not None,
            "sampling_verified_at_http": evidence is not None,
            "events_compaction": {
                "compaction_interval": 5,
                "overlap_size": 2,
                "token_threshold": 14336,
                "event_retention_size": 5,
                "summarizer": official_compaction(settings.sampling),
                "source": "data/HARNESS_README.md section 7.2, scoring entrypoint settings",
            },
            "context_cache": {"min_tokens": 2048, "ttl_seconds": 1800, "cache_intervals": 10},
            "sandbox_storage": "isolated /data bind mounts",
            "httpbin_policy": "Exact base plugin pin on Requests; excluded elsewhere",
        },
        "compatibility_evidence": str(evidence) if evidence else None,
        "selection_rule": "Baseline only after every planned development task observation exists",
        "stop_conditions": "Abort on serving failure, input drift or HTTP sampling mismatch; retain completed rows",
        "search_budget": None,
        "l4_replay_gate": "pending; H200 TP=1 is not L4 parity",
        "registered_at_utc": timestamp(),
    }
    if registration:
        allowed = {
            "parent_exp",
            "hypothesis",
            "single_change",
            "selection_rule",
            "search_budget",
            "method",
            "campaign",
            "completion_decision",
        }
        if unknown := registration.keys() - allowed:
            raise ValueError(f"Unsupported comparison registration fields: {sorted(unknown)}")
        plan.update(registration)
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


def adapter_names(submission: Path) -> list[str]:
    from adk_submission import discover_adapters  # ty: ignore[unresolved-import]

    return sorted(discover_adapters(str(submission)).adapters)


def register_baseline(evidence: Path, *, registration: dict[str, Any] | None = None) -> Path:
    proof = json.loads((evidence / "status.json").read_text())
    if proof.get("status") != "done" or not proof.get("compatibility_passed"):
        raise ValueError("Baseline requires completed TP=1 tool/HTTP compatibility evidence")
    binding, gpu = preflight()
    proof_plan = verify_snapshot(evidence)
    candidate_label = proof_plan["candidate_label"]
    if not re.fullmatch(r"[a-z0-9-]+", candidate_label):
        raise ValueError("Candidate label must be a lowercase slug")
    if sha256(ROOT / "runtime/dev_health.json") != sha256(evidence / "config/dev_health.json"):
        raise ValueError("Compatibility health binding changed")
    source = ROOT / proof_plan["candidate_source"]
    if tree_digest(source) != proof_plan["candidate_sha256"]:
        raise ValueError("Candidate source changed after compatibility evidence")
    for relative, digest in proof_plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"Runner changed after compatibility evidence: {relative}")
    now = datetime.now(UTC)
    indexes = [
        int(path.name.split("_")[1])
        for folder in (
            ROOT / "experiments",
            ROOT / ".runtime/stopped-runs",
            ROOT / ".runtime/superseded-registrations",
        )
        for path in folder.glob("????-??-??_???_*")
    ]
    index = max(indexes, default=0) + 1
    run = ROOT / "experiments" / f"{now:%Y-%m-%d}_{index:03d}_{candidate_label}"
    run.mkdir()
    populate(
        run,
        frozen_dev_ids(ROOT),
        binding,
        gpu,
        diagnostic=False,
        evidence=evidence,
        submission_source=source,
        candidate_label=candidate_label,
        registration=registration,
    )
    if tree_digest(run / "config/submission") != tree_digest(evidence / "config/submission"):
        raise ValueError("Baseline candidate differs from compatibility candidate")
    template = (ROOT / "skills/gemma4-developer-agent/experiment-template.md").read_text()
    template = template.replace("{{EXP_ID}}", run.name).replace(
        "{{TITLE}}", candidate_label + (" comparison" if registration else " baseline")
    )
    plan = json.loads((run / "run.json").read_text())
    fields = {
        "exp_id / UTC date / phase / run_type": f"{run.name}; {now:%Y-%m-%d}; A; evaluation",
        "parent_exp / candidate_hash": f"{plan['parent_exp']}; {plan['candidate_sha256']}",
        "hypothesis": plan["hypothesis"],
        "intentional change; bundled component changes": plan["single_change"],
        "split_id / eval_protocol / manifest + ID hashes": (
            f"cv_v1 / dev; {plan['split_manifest_sha256']}; {plan['task_ids_sha256']}"
        ),
        "dataset + frozen health manifest hashes": (
            f"{plan['dataset_sha256']}; {plan['health_manifest_sha256']}"
        ),
        "model revision / adapter / tool schema": (
            f"{plan['model_revision']}; adapters={plan['harness']['adapters_registered']}; candidate-declared ADK tools"
        ),
        "research_context paths/hashes and purpose": "run.json research_context; consulted, solver-excluded",
        "solver_artifacts source/snapshot/submission paths and hashes": (
            "run.json solver_artifacts; byte-identical declared candidate snapshot"
        ),
        "exact wheels / Docker / hardware / effective sampling+budgets": (
            f"v28 / frozen health digest / H200 GPU {plan['hardware']['cuda_visible_devices']} TP=1; 32768 context; "
            f"candidate YAML: {sample_settings(run / 'config/submission').budgets}; "
            f"sampling: {sample_settings(run / 'config/submission').sampling}; "
            "scoring compaction interval=5. Full versions and exceptions in run.json"
        ),
        "seeds / search budget / expected task \u00d7 seed count": (
            "No seed injected; one unseeded replicate; no search; 75 observations"
        ),
        "paired selection rule / runtime reserve / stop conditions": (
            plan["selection_rule"] + "; L4/reserve gate pending; "
            "stop on source, environment or HTTP drift and retain completed rows"
        ),
    }
    for field, value in fields.items():
        template = template.replace(f"| {field} | |", f"| {field} | {value} |")
    for condition in (
        "A concrete research hypothesis",
        "Appropriate protocol",
        "Final candidate/model feedback",
        "Solver cannot access",
        "Versions and effective settings",
        "Selected prompts/skills",
        "Research sources",
        "No independent-gain claim",
    ):
        template = template.replace(f"- [ ] {condition}", f"- [x] {condition}")
    template = template.replace(
        "- [ ] Paired baseline/candidate use identical tasks, seeds, health mask and runtime.",
        "- Not applicable: initial unseeded baseline, without a paired candidate or gain claim.",
    )
    template += (
        "\nStatus at registration: no research observations or quality metrics. Primary denominator "
        "is all 75 tasks; frozen strict healthy-only denominator is 59. Keep official PASS even "
        "outside that mask. Unchanged SDK verifier; local offline sandbox and serving metadata "
        "exceptions are explicit in run.json. Hidden-entrypoint, Kaggle hardware, L4/runtime and "
        "external repository parity remain unverified. Final and selection stay closed.\n"
    )
    (run / "experiment.md").write_text(template)
    path = ROOT / "experiments/README.md"
    text = path.read_text().replace(
        "No research experiments have run yet. Add a planned row when a baseline or method\ncomparison starts; update that row with its completed metrics and decision.",
        "Registered research evaluations are listed below. Partial runs cannot establish gains.",
    )
    row = (
        f"| [{run.name}]({run.name}/experiment.md) | cv_v1 dev, unseeded replicate | "
        f"75 planned | [Status / progress]({run.name}/metrics.json) | pending |\n"
    )
    separator = "|---|---|---:|---|---|\n"
    if separator in text:
        text = text.replace(separator, separator + row, 1)
    else:
        text += "\n| Experiment | Protocol | Observations | Status | Decision |\n" + separator + row
    path.write_text(text)
    return run


def rebuild_rows(run: Path, ids: list[str], replicates: list[int]) -> list[dict[str, Any]]:
    rows = observations(run, ids, replicates, key_name="replicate_id")
    temporary = run / "per_task.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temporary.replace(run / "per_task.jsonl")
    return rows


async def evaluate_observation(
    run: Path, task: Any, replicate: int, models: Any, audit: RequestAudit, adapters: Any
) -> dict[str, Any]:
    from google.adk.agents.context_cache_config import (  # ty: ignore[unresolved-import]
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from swegemma.config import EvalConfig  # ty: ignore[unresolved-import]
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]
    from swegemma.results import append_task_result  # ty: ignore[unresolved-import]

    directory = run / f"artifacts/replicate-{replicate}" / task.instance_id
    attempt = next_attempt(directory)
    wheels, fingerprint = verified_task_wheels(task.instance_id, WHEEL_PROFILES)
    configure_wheel_cache(fingerprint)
    submission = run / "config/submission"
    settings = sample_settings(submission)
    audit.activate(
        attempt / "http_requests.jsonl", settings.sampling.get("seed"), sampling=settings.sampling
    )
    config = EvalConfig(
        tasks_path=run / "artifacts/evaluator_tasks.jsonl",
        snapshots_dir=ROOT / "data/snapshots",
        results_dir=attempt / "evaluator",
        submission_dir=submission,
        models=models,
        image=HEALTH_IMAGE,
        sandbox="docker",
        wheels_dir=wheels,
        graph_dir=str(ROOT / "data/graphs"),
        embeddings_dir=str(ROOT / "data/embeddings"),
        **settings.budgets,
        adapter_manifest=adapters,
        display_mode="quiet",
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5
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
            "replicate_id": replicate,
            "effective_http_seed": settings.sampling.get("seed"),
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
        "seed": None,
        "replicate_id": replicate,
        "effective_http_seed": settings.sampling.get("seed"),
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
        "http_requests_by_kind": dict(audit.requests_by_kind),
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
    selection = plan["eval_protocol"] == "selection"
    status_path = run / ("status.json" if diagnostic else "metrics.json")
    ids = (run / "splits/eval_ids.txt").read_text().splitlines()
    if selection:
        from gemma4_agent.evaluation.selection import frozen_selection_ids, publish_status

        if run != ROOT / ".runtime/closed-selection" / run.name or ids != frozen_selection_ids(
            ROOT
        ):
            raise ValueError("Selection must execute the complete frozen pool in closed storage")

    def save_status(status: dict[str, Any]) -> None:
        write_json(status_path, status)
        if selection:
            publish_status(run, ROOT)

    rows = rebuild_rows(run, ids, plan["replicates"])
    if len(rows) == plan["planned_observations"]:
        print("All planned observations already exist; no inference launched.")
        return
    preflight()
    if os.environ["CUDA_VISIBLE_DEVICES"] != plan["hardware"]["cuda_visible_devices"]:
        raise ValueError("Physical GPU differs from the registered assignment")
    for relative, digest in plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError(f"Runner source changed since registration: {relative}")
    for number in (port, audit_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", number))
    submission = run / "config/submission"
    adapters = discover_adapters(str(submission))
    if sorted(adapters.adapters) != plan["harness"]["adapters_registered"]:
        raise ValueError("Discovered adapters differ from the registered candidate")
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
            max_model_len=MODEL_CONTEXT,
            dtype="bfloat16",
            gpu_memory_utilization=0.90,
            enable_auto_tool_choice=True,
            enable_lora=bool(adapters.adapters),
            max_loras=8,
            max_lora_rank=128,
            tensor_parallel_size=1,
            startup_timeout=1200,
        ),
        adapter_manifest=adapters,
    )
    server.log_path = str(session / "vllm.log")
    overlay_wheel, overlay_record = verified_serving_overlay()
    apply_serving_overlay(server, overlay_wheel)
    write_json(session / "serving_overlay.json", overlay_record, exclusive=True)
    compaction = official_compaction(sample_settings(submission).sampling)
    if compaction != plan["effective_config"]["events_compaction"]["summarizer"]:
        raise ValueError("Installed ADK compaction changed since registration")
    audit = RequestAudit(
        audit_port,
        f"http://127.0.0.1:{port}",
        compaction_prefix=compaction["http_prompt_prefix"],
    )
    status = json.loads(status_path.read_text())
    status.update(status="running", incomplete=True, pid=os.getpid(), current_observation=None)
    status["started_at_utc"] = status.get("started_at_utc") or timestamp()
    save_status(status)
    # Load only registered rows; labels remain evaluator inputs, outside solver artifacts.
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
        with httpx.Client(trust_env=False) as client:
            response = client.get(f"http://127.0.0.1:{port}/v1/models")
            response.raise_for_status()
            served_models = sorted(model["id"] for model in response.json()["data"])
        if not set(adapters.adapters).issubset(served_models):
            raise ValueError("Declared adapters are absent from the live model registry")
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
                "gpu_mapping": plan["hardware"]["cuda_visible_devices"] + " -> cuda:0",
                "tp": 1,
                "adapters": sorted(adapters.adapters),
                "served_model_ids": served_models,
                "server_pid": server.process.pid,
            },
        )
        seen = {(row["instance_id"], row["replicate_id"]) for row in rows}
        for replicate in plan["replicates"]:
            for iid in ids:
                if (iid, replicate) in seen:
                    continue
                status["current_observation"] = {"instance_id": iid, "replicate_id": replicate}
                save_status(status)
                row = asyncio.run(
                    evaluate_observation(run, tasks[iid], replicate, models, audit, adapters)
                )
                rows = rebuild_rows(run, ids, plan["replicates"])
                status["progress"] = {
                    "completed": len(rows),
                    "planned": plan["planned_observations"],
                    "observed_passes": sum(r["resolved"] for r in rows),
                    "partial": True,
                }
                save_status(status)
                print(
                    json.dumps(
                        {
                            **({} if selection else {"instance_id": iid}),
                            "replicate_id": replicate,
                            **({} if selection else {"outcome": row["outcome"]}),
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
        write_runtime_loading(run)
        derived = summarize(
            cast(list[EvaluationRow], rows),
            ids,
            [],
            ["encode/httpx"],
            health,
            replicates=plan["replicates"],
        )
        status.update(
            status="done",
            incomplete=False,
            derived=derived,
            decision="inconclusive" if diagnostic else plan.get("completion_decision", "baseline"),
            current_observation=None,
            finished_at_utc=timestamp(),
            progress={
                "completed": len(rows),
                "planned": plan["planned_observations"],
                "observed_passes": sum(row["resolved"] for row in rows),
                "partial": False,
            },
        )
        if diagnostic:
            status["compatibility_passed"] = all(
                row["http_requests_by_kind"].get("agent", 0) > 0
                and not row["http_sampling_errors"]
                and row["n_tool_calls"] > 0
                for row in rows
            )
        else:
            write_json(run / "derived_metrics.json", derived, exclusive=True)
            status["decision_reason"] = (
                "Complete common-protocol system measurement; no paired RNG or component gain claimed"
                if plan.get("campaign")
                else "Complete declared baseline; no comparison gain claimed"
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
        save_status(status)
        if audit.thread.is_alive():
            audit.stop()
        else:
            audit.server.server_close()
        server.stop()


def write_runtime_loading(run: Path) -> None:
    """Retain the actual solver-facing HTTP prompt, tools and sampling as compatibility evidence."""
    plan = json.loads((run / "run.json").read_text())
    first = None
    model_ids: set[str] = set()
    errors = []
    count = 0
    for path in sorted((run / "artifacts").glob("replicate-*/*/attempt-*/http_requests.jsonl")):
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record["sampling_error"]:
                    errors.append(record["sampling_error"])
                if record["request_kind"] == "agent":
                    payload = record["request"]
                    first = first or payload
                    model_ids.add(payload["model"])
                    count += 1
    if first is None:
        raise ValueError("No observed agent HTTP request for compatibility evidence")
    keys = (
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "max_completion_tokens",
        "seed",
        "thinking_token_budget",
        "chat_template_kwargs",
    )
    write_json(
        run / "runtime_loading.json",
        {
            "candidate_sha256": plan["candidate_sha256"],
            "requested_sampling": plan["effective_config"]["requested_sampling"],
            "observed_sampling": {k: first.get(k) for k in keys},
            "observed_model_ids": sorted(model_ids),
            "messages": first["messages"],
            "tool_schemas": first.get("tools", []),
            "agent_http_requests": count,
            "http_sampling_errors": errors,
            "top_k_policy": "Observe the SDK's unchanged HTTP propagation; omitted values use model defaults",
        },
        exclusive=True,
    )
