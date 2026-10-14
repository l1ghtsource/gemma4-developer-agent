import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.evaluation.budget_overlay import overlay_metadata
from gemma4_agent.evaluation.compatibility_fixture import create_fixture
from gemma4_agent.evaluation.external_split import freeze_external
from gemma4_agent.evaluation.gemma4_parser import apply_parser_overlay, build_parser_overlay
from gemma4_agent.evaluation.process_cleanup import cleanup_workers, remove_sandbox
from gemma4_agent.evaluation.serving_health import HEALTH_POLICY, watch_health
from gemma4_agent.harnesses.kaggle_candidates import METHODS, build_kaggle
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json
from scripts.runtime.serving_overlay import apply_serving_overlay, verified_serving_overlay


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


def model_manifest_digest(root: Path) -> str:
    """Locate model assets at the explicit workspace, including frozen-source launches."""
    return hashlib.sha256(
        (root / "models/gemma-4-31b-it-qat-w4a16-ct/download_manifest.json").read_bytes()
    ).hexdigest()


def metrics(rows: list[dict[str, Any]], ids: list[str], startup_s: float) -> dict[str, Any]:
    """Use a fixed external317 denominator and separately qualify sequential L4 cost."""
    by_id = {row["instance_id"]: row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != set(ids):
        raise ValueError("Missing, duplicate or unplanned external observations")
    costs = [by_id[i]["phase1_l4_virtual_s"] for i in ids]
    complete_usage = all(r["l4_clock_complete"] for r in rows)
    projected = startup_s + sum(costs) * 120 / len(ids)
    elapsed = startup_s
    within = 0
    completed = 0
    budget = 43200 * len(ids) / 120
    for iid in ids:
        elapsed += by_id[iid]["phase1_l4_virtual_s"]
        if elapsed > budget:
            break
        completed += 1
        within += by_id[iid]["resolved"]
    per_repo: dict[str, list[bool]] = {}
    outcomes: dict[str, int] = {}
    for row in rows:
        per_repo.setdefault(row["repo"], []).append(row["resolved"])
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    return {
        "n_tasks": len(ids),
        "n_eval": len(rows),
        "n_solved": sum(r["resolved"] for r in rows),
        "resolve_rate_all": sum(r["resolved"] for r in rows) / len(ids),
        "resolve_rate_healthy": None,
        "health_status": "Inherited Andrey validation; strict healthy-only mask unavailable",
        "outcome_counts": outcomes,
        "per_repo": {
            k: {"n": len(v), "n_solved": sum(v), "resolve_rate": sum(v) / len(v)}
            for k, v in per_repo.items()
        },
        "repo_macro": statistics.mean(sum(v) / len(v) for v in per_repo.values()),
        "l4_virtual": {
            "complete_usage": complete_usage,
            "startup_h200_s": startup_s,
            "sum_phase1_s": sum(costs),
            "mean_phase1_s": statistics.mean(costs),
            "max_phase1_s": max(costs),
            "projected_120_tasks_s": projected,
            "development_reserve_s": 7200,
            "projected_with_reserve_s": projected + 7200,
            "passes_fitted_reserve_rule": complete_usage and projected + 7200 <= 43200,
            "real_l4_qualified": False,
            "budget_s": 43200,
            "budget_scaled_to_planned_s": budget,
            "budget_scaled_to_317_s": budget if len(ids) == 317 else None,
            "completed_before_scaled_budget": completed,
            "resolved_before_scaled_budget": within,
            "budget_prefix_resolve_rate_all": within / len(ids),
            "limitation": "Sequential TP4 L4 token-latency estimate; H200 setup/tools retained. Prefix uses frozen source task order and registered per-task budgets. Does not establish real L4 memory/batching or runtime compliance.",
        },
    }


def prepare(
    root: Path,
    run: Path,
    candidate: Path,
    ids: list[str],
    backend: Path,
    *,
    diagnostic: bool,
    fixture: Path | None = None,
    parser_overlay: Path | None = None,
    evaluation_sdk: Path | None = None,
) -> None:
    for name in ("config", "splits", "logs", "artifacts"):
        (run / name).mkdir(parents=True, exist_ok=False)
    shutil.copytree(candidate, run / "config/submission")
    shutil.copy2(candidate.parent / "candidate_source.json", run / "config/candidate_source.json")
    if evaluation_sdk is not None:
        shutil.copytree(
            evaluation_sdk,
            run / "config/evaluation-sdk",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    if parser_overlay is not None:
        shutil.copytree(
            parser_overlay,
            run / "config/serving-overlay",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    shutil.copytree(backend, run / "config/validation-backend")
    if fixture is not None:
        if not diagnostic:
            raise ValueError("Technical fixtures cannot enter research experiments")
        shutil.copytree(fixture, run / "config/evaluator-fixture")
    isolation = run / "config/validation-backend/scripts/isolate.sh"
    original = isolation.read_text()
    lock_open = "      exec {LOCKFD}>$SLOTS/$c"
    if original.count(lock_open) != 1:
        raise ValueError("Unexpected pinned isolation CPU-lock implementation")
    isolation.with_name("isolate-shared-locks.sh").write_text(
        original.replace(
            lock_open,
            '      if [ -f "$SLOTS/$c" ]; then\n'
            '        exec {LOCKFD}<"$SLOTS/$c"\n'
            "      else\n"
            '        exec {LOCKFD}>"$SLOTS/$c"\n'
            "      fi",
        )
    )
    for relative in ("src/gemma4_agent", "scripts"):
        shutil.copytree(
            root / relative, run / "config" / relative, ignore=shutil.ignore_patterns("__pycache__")
        )
    shutil.copy2(root / "experiments/_splits/cv_v2/manifest.json", run / "splits/manifest.json")
    (run / "splits/eval_ids.txt").write_text("\n".join(ids) + "\n")
    source = json.loads((candidate.parent / "candidate_source.json").read_text())
    budgets = source["evaluation_budgets"]
    from adk_submission import discover_adapters  # ty: ignore[unresolved-import]

    declared_adapters = sorted(discover_adapters(str(candidate)).adapters)
    plan = {
        "schema_version": "runtime_diagnostic_v1" if diagnostic else "experiment_v2",
        "exp_id": run.name,
        "parent_exp": source["parent_exp"],
        "phase": "A",
        "run_type": source.get("run_type", "evaluation"),
        "hypothesis": source.get(
            "hypothesis",
            f"Measure the declared Kaggle port of {source['method']} on exact external317 with shared batched Gemma inference",
        ),
        "single_change": source.get(
            "single_change",
            "Bundled declarative ADK transfer, sandbox skill tools and common batched runner; substitutions recorded, no individual causal claim",
        ),
        "variant": source.get("variant", "original"),
        "declared_adapters": declared_adapters,
        "development_cohort": source.get("development_cohort"),
        "common_runtime_change": source.get("common_runtime_change"),
        "evaluation_sdk_sha256": tree_digest(run / "config/evaluation-sdk")
        if evaluation_sdk is not None
        else None,
        "serving_parser_overlay": json.loads((parser_overlay / "metadata.json").read_text())
        if parser_overlay is not None
        else None,
        "failure_analysis": {
            "path": source.get("failure_analysis_path"),
            "sha256": source.get("failure_analysis_sha256"),
        },
        "split_id": "cv_v2",
        "eval_protocol": "external_dev",
        "seeds": [],
        "replicates": [0],
        "observation_key": "replicate_id",
        "effective_http_seed": None,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_snapshot_sha256": tree_digest(run / "config/src"),
        "harness": {
            name: importlib.metadata.version(name)
            for name in (
                "swegemma",
                "adk-submission",
                "adk-eval-core",
                "google-adk",
                "litellm",
                "vllm",
            )
        },
        "budget_overlay": overlay_metadata(),
        "controller_health_policy": HEALTH_POLICY,
        "sandbox_uv": {
            "path": str(root / ".runtime/external-tools/uv"),
            "sha256": hashlib.sha256(
                (root / ".runtime/external-tools/uv").read_bytes()
            ).hexdigest(),
            "version": "0.8.16",
        },
        "planned_observations": len(ids),
        "method": source["method"],
        "validation_data": str(run / "config/evaluator-fixture")
        if fixture is not None
        else str(root / "data/external317"),
        "technical_fixture": fixture is not None,
        "candidate_sha256": tree_digest(candidate),
        "dataset_sha256": json.loads((run / "splits/manifest.json").read_text())["dataset_sha256"],
        "split_manifest_sha256": hashlib.sha256(
            (run / "splits/manifest.json").read_bytes()
        ).hexdigest(),
        "task_ids_sha256": hashlib.sha256((run / "splits/eval_ids.txt").read_bytes()).hexdigest(),
        "input_hashes": {"config/" + p: h for p, h in tree_hashes(run / "config").items()}
        | {"splits/" + p: h for p, h in tree_hashes(run / "splits").items()},
        "solver_artifacts": [
            {"submission_path": p, "snapshot_path": "config/submission/" + p, "sha256": h}
            for p, h in tree_hashes(candidate).items()
        ],
        "research_context": [
            {"path": p, "sha256": hashlib.sha256((root / p).read_bytes()).hexdigest()}
            for p in (
                "skills/gemma4-developer-agent/validation.md",
                "skills/gemma4-developer-agent/experiments.md",
                "about_task/gpt_research/deep-research-report.md",
            )
        ],
        "effective_config": {
            "max_model_len": 32768,
            "sampling": source["sampling"],
            "stage_sampling": source.get("stage_sampling", {}),
            "max_tool_calls": budgets["max_tool_calls"],
            "max_turns": budgets["max_turns"],
            "max_time_minutes": budgets["max_time_minutes"],
            "command_timeout_seconds": budgets["timeout_seconds"],
            "budget_profile": source["budget_profile"],
            "h200_session_hang_guard_factor": 3,
            "http_transport": "Direct AsyncOpenAI/httpx observation; one connection per worker; timeout 1900s exceeds the session hang guard; SDK HTTP retries disabled, ADK retry plugin unchanged",
            "limits_policy": "User-authorized experiment budgets from eval_config.yaml; virtual L4 session timeout and Andrey 3x H200 hang guard; inherited output/continuation defaults",
            "l4_pace": "virtual",
            "skill_executor_clock": "virtual_l4_task_origin_v1",
            "l4_formula": {"out": 0.0289, "new": 0.00069, "ctx": 0.000055},
        },
        "hardware": {
            "gpu": "H200",
            "physical_gpus": [4, 5, 6, 7],
            "servers": 4,
            "tensor_parallel_size_per_server": 1,
        },
        "model": "gemma-4-31b-it-qat-w4a16-ct",
        "model_manifest_sha256": model_manifest_digest(root),
        "validation_backend": (
            "Byte-pinned Andrey swegemma_eval.py/isolate.sh; same external data, locks, "
            "snapshots and tests; the explicitly registered official SDK changes protected-file "
            "patch handling for all controls and descendants"
            if evaluation_sdk is not None
            else "Byte-pinned Andrey swegemma_eval.py/isolate.sh; same external locks, snapshots and scoring; no new filtering"
        ),
        "execution_overlay": "Read-open existing shared CPU slot lock files so another user can flock them; isolation and scoring unchanged. Independent reflink copy of Andrey uv 0.8.16 cache",
        "selection_rule": source.get(
            "selection_rule",
            "Compare complete external317 micro/macro and errors; qualify against 12h/120 sequential virtual-L4 projection before choosing a submission",
        ),
        "search_budget": source.get(
            "search_budget",
            {
                "candidates": len(METHODS),
                "observations_per_candidate": 317,
                "replicates": 1,
            },
        ),
        "registered_at_utc": timestamp(),
    }
    write_json(run / "run.json", plan, exclusive=True)
    write_json(
        run / ("status.json" if diagnostic else "metrics.json"),
        {
            "schema_version": plan["schema_version"],
            "status": "planned",
            "incomplete": True,
            "derived": None,
            "progress": {"completed": 0, "planned": len(ids)},
            "decision": "pending",
        },
        exclusive=True,
    )
    if not diagnostic:
        cohort: dict[str, Any] = source.get("development_cohort") or {}
        cohort_summary = (
            f"{cohort.get('purpose', 'complete external development evaluation')}, {len(ids)} tasks. "
            "Actual IDs are in splits/eval_ids.txt; selection reasons and source hashes are in run.json."
        )
        with zipfile.ZipFile(
            run / "artifacts/submission.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted((run / "config/submission").rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(run / "config/submission"))
        (run / "experiment.md").write_text(
            f"# {run.name}\n\nHypothesis: {plan['hypothesis']}.\n\nParent: {plan['parent_exp']}. One unseeded replicate on {len(ids)} registered cv_v2 development tasks. No native-equivalence or blind-validation claim.\n\nDevelopment cohort: {cohort_summary} A selected regression cohort is diagnostic development evidence, not the complete external317 score.\n\nThe evaluated directory config/submission is the root of artifacts/submission.zip. Official compile_submission and registered tools execute every model session. Python deterministic helpers are packaged as skills.\n\nSubstitutions and original source pins: config/candidate_source.json. Immutable inputs: run.json and config/.\n\nTask/tool/turn budgets: {budgets}. Output/continuation defaults are recorded. Virtual L4 timing uses Andrey's fit; no measured L4 compliance is claimed. The private Kaggle eval-config loader is not shipped; submitted budget configuration requires a deployment check. Complete raw and budget-qualified metrics are required before candidate selection.\n\nStatus: planned.\n"
        )


def rebuild(run: Path, ids: list[str], *, startup_s: float, diagnostic: bool) -> dict[str, Any]:
    rows = [
        json.loads(p.read_text()) for p in sorted((run / "artifacts").glob("*/observation.json"))
    ]
    ordered = {r["instance_id"]: r for r in rows}
    if set(ordered) - set(ids) or len(ordered) != len(rows):
        raise ValueError("Duplicate or unplanned result")
    (run / "per_task.jsonl").write_text(
        "".join(json.dumps(ordered[i]) + "\n" for i in ids if i in ordered)
    )
    path = run / ("status.json" if diagnostic else "metrics.json")
    state = json.loads(path.read_text())
    done = len(rows) == len(ids)
    state.update(
        status="done" if done else "running",
        incomplete=not done,
        pid=os.getpid(),
        progress={
            "completed": len(rows),
            "planned": len(ids),
            "observed_passes": sum(r["resolved"] for r in rows),
            "partial": not done,
        },
    )
    if done:
        derived = metrics(rows, ids, startup_s)
        interrupted = sum(len(c["interrupted_task_ids"]) for c in state.get("continuations", []))
        derived["l4_virtual"].update(
            infrastructure_interrupted_attempts=interrupted,
            includes_interrupted_attempt_costs=False,
            end_to_end_research_clock_complete=interrupted == 0,
        )
        state.update(
            derived=derived,
            finished_at_utc=timestamp(),
            decision="inconclusive",
            decision_reason="Complete development measurement; pending cross-method comparison and real L4 qualification",
        )
    write_json(path, state)
    return state


async def jobs(
    root: Path,
    runs: list[Path],
    ids: list[str],
    ports: list[int],
    workers_per_gpu: int,
    *,
    startup_s: float,
    diagnostic: bool,
) -> None:
    """One process/sandbox per observation; a shared fair queue feeds least-loaded servers."""
    queue: asyncio.Queue[tuple[Path, str]] = asyncio.Queue()
    for iid in ids:
        for run in runs:
            if not (run / "artifacts" / iid / "observation.json").exists():
                queue.put_nowait((run, iid))
    loads = dict.fromkeys(ports, 0)
    active: dict[int, asyncio.subprocess.Process] = {}

    async def consume() -> None:
        while not queue.empty():
            run, iid = queue.get_nowait()
            port = min(ports, key=lambda p: loads[p])
            loads[port] += 1
            parent = root / ".runtime/pool-sandboxes" / run.name
            parent.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=iid + "-", dir=parent))
            plan = json.loads((run / "run.json").read_text())
            paths = [run / "config/src", run / "config"]
            if plan.get("evaluation_sdk_sha256"):
                sdk = run / "config/evaluation-sdk"
                if tree_digest(sdk) != plan["evaluation_sdk_sha256"]:
                    raise ValueError("Frozen evaluation SDK changed")
                paths.insert(0, sdk)
            env = os.environ | {
                "PYTHONPATH": os.pathsep.join(map(str, paths)),
                "TMPDIR": str(temporary),
                "SWE_DATA": str(root / "data"),
                "SWE_EXT_LOCKS": str(Path(plan["validation_data"]) / "locks"),
                "SANDBOX_PYTHON": "/home/ryzhichkin/.pyenv/versions/3.13.7/bin/python3.13",
                "SANDBOX_CPUS": "2",
                "UV_CACHE_DIR": str(root / ".runtime/external-uv-cache-v0816"),
                "PATH": str(root / ".runtime/external-tools") + os.pathsep + os.environ["PATH"],
                "SETUPTOOLS_SCM_PRETEND_VERSION": "0.1.0",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            }
            log = (run / "logs" / (iid + ".log")).open("w")
            process = None
            try:
                spawning = asyncio.create_task(
                    asyncio.create_subprocess_exec(
                        str(root / ".venv-eval/bin/python"),
                        "-m",
                        "scripts.harnesses.kaggle_pool",
                        "worker",
                        "--root",
                        str(root),
                        "--run",
                        str(run),
                        "--iid",
                        iid,
                        "--port",
                        str(port),
                        "--backend",
                        str(run / "config/validation-backend/scripts/swegemma_eval.py"),
                        env=env,
                        cwd=run / "config",
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                )
                try:
                    process = await asyncio.shield(spawning)
                except BaseException:
                    process = await spawning
                    raise
                active[process.pid] = process
                code = await process.wait()
                if code:
                    raise RuntimeError(
                        f"Worker failed for {run.name}/{iid}, exit {code}; preserved log {log.name}"
                    )
                state = rebuild(run, ids, startup_s=startup_s, diagnostic=diagnostic)
                print(
                    json.dumps(
                        {
                            "experiment": run.name,
                            "progress": state["progress"],
                            "server_loads": loads,
                        }
                    ),
                    flush=True,
                )
            finally:
                if process is not None:
                    if process.returncode is None:
                        await asyncio.to_thread(cleanup_workers, process.pid, temporary)
                        await process.wait()
                    else:
                        await asyncio.to_thread(cleanup_workers, process.pid, temporary)
                    active.pop(process.pid, None)
                log.close()
                loads[port] -= 1
                try:
                    await asyncio.to_thread(remove_sandbox, temporary)
                except OSError as error:
                    retained = root / ".runtime/pool-cleanup-errors" / (temporary.name + ".json")
                    write_json(
                        retained,
                        {"sandbox": str(temporary), "error": str(error), "at_utc": timestamp()},
                    )
                    print(json.dumps({"cleanup_error": str(retained)}), flush=True)
                queue.task_done()

    tasks = [
        asyncio.create_task(consume())
        for _ in range(min(queue.qsize(), len(ports) * workers_per_gpu))
    ]
    group = asyncio.gather(*tasks)
    monitor = asyncio.create_task(
        watch_health(ports, root / ".runtime/diagnostics/serving-health" / f"{os.getpid()}.json")
    )
    try:
        finished, _ = await asyncio.wait((group, monitor), return_when=asyncio.FIRST_COMPLETED)
        if monitor in finished:
            await monitor
        await group
    finally:
        monitor.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(group, monitor, return_exceptions=True)


def reusable_probe(old: Path, current: Path, fixture_id: str) -> bool:
    """Reuse only a passing technical probe of identical solver and runtime inputs."""
    if not (old / "run.json").is_file():
        return False
    result = old / "artifacts" / fixture_id / "observation.json"
    if not result.is_file():
        return False
    previous = json.loads((old / "run.json").read_text())
    present = json.loads((current / "run.json").read_text())
    keys = (
        "candidate_sha256",
        "effective_config",
        "harness",
        "model_manifest_sha256",
        "sandbox_uv",
        "budget_overlay",
        "serving_parser_overlay",
    )
    if any(previous.get(k) != present.get(k) for k in keys):
        return False
    execution_files = (
        "config/src/gemma4_agent/evaluation/kaggle_worker.py",
        "config/src/gemma4_agent/evaluation/l4_clock.py",
        "config/src/gemma4_agent/evaluation/budget_overlay.py",
        "config/scripts/runtime/request_audit.py",
        "config/src/gemma4_agent/evaluation/http_observer.py",
    )
    if any(
        previous["input_hashes"].get(p) != present["input_hashes"].get(p) for p in execution_files
    ):
        return False
    row = json.loads(result.read_text())
    if not row["resolved"] or row["http_sampling_errors"] or not row["l4_clock_complete"]:
        return False
    if tree_digest(old / "config/validation-backend") != tree_digest(
        current / "config/validation-backend"
    ):
        return False
    for relative, expected in previous["input_hashes"].items():
        if hashlib.sha256((old / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("Reused technical input changed: " + relative)
    write_json(
        current / "reused_evidence.json",
        {
            "source": str(old),
            "observation_sha256": hashlib.sha256(result.read_bytes()).hexdigest(),
            "reason": "Identical solver, sampling, model, SDK and backend; unrelated candidate changed",
        },
    )
    return True


def start_servers(
    root: Path,
    diagnostic: Path,
    base_port: int,
    parser_overlay: Path | None = None,
    adapters: dict[str, str] | None = None,
) -> tuple[list[Any], float]:
    """Start four identical TP1 servers on GPUs 4-7 for research or technical profiling."""
    from adk_submission import VllmConfig, VllmServer  # ty: ignore[unresolved-import]

    servers: list[Any] = []
    ports = list(range(base_port, base_port + 4))
    overlay, record = verified_serving_overlay(root)
    write_json(diagnostic / "serving_overlay.json", record)
    for gpu, port in zip([4, 5, 6, 7], ports, strict=True):
        server = VllmServer(
            VllmConfig(
                model=str(root / "models/gemma-4-31b-it-qat-w4a16-ct"),
                port=port,
                host="127.0.0.1",
                tool_call_parser="gemma4",
                reasoning_parser="gemma4",
                max_model_len=32768,
                dtype="bfloat16",
                enable_lora=bool(adapters),
                max_lora_rank=128,
                tensor_parallel_size=1,
                gpu_memory_utilization=0.90,
                startup_timeout=1200,
                extra_args=[
                    "--max-num-seqs",
                    "64",
                    "--served-model-name",
                    "gemma-4-31b-it-qat-w4a16-ct",
                ],
            ),
            lora_modules=adapters,
        )
        server.log_path = str(diagnostic / f"vllm-gpu{gpu}.log")
        apply_serving_overlay(server, overlay)
        if parser_overlay is not None:
            apply_parser_overlay(server, parser_overlay)
        builder = server.build_env

        def env(build: Any = builder, physical_gpu: int = gpu) -> dict[str, str]:
            return build() | {
                "CUDA_VISIBLE_DEVICES": str(physical_gpu),
                "GLOO_SOCKET_IFNAME": "lo",
                "NCCL_SOCKET_IFNAME": "lo",
                "VLLM_HOST_IP": "127.0.0.1",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "HF_HUB_OFFLINE": "1",
            }

        server.build_env = env
        servers.append(server)
    try:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(lambda s: s.start(), servers):
                if result is False:
                    raise RuntimeError("vLLM startup failed")
        startup_s = time.perf_counter() - start
        for port in ports:
            response = httpx.get(f"http://127.0.0.1:{port}/health", trust_env=False)
            response.raise_for_status()
        return servers, startup_s
    except BaseException:
        for server in servers:
            server.stop()
        raise


def campaign(
    root: Path,
    workers_per_gpu: int = 12,
    base_port: int = 8440,
    reuse_probes: Path | None = None,
    profile_request: Path | None = None,
    budget_profile: str = "andrey",
    variant: str = "original",
) -> None:
    if variant not in {"original", "recovery-v1"}:
        raise ValueError("Unknown campaign variant")
    if variant == "recovery-v1" and budget_profile != "andrey":
        raise ValueError("Recovery comparisons retain the registered Andrey budget profile")
    freeze_external(root, root / "data/external317", check=True)
    diagnostic = (
        root / ".runtime/diagnostics/kaggle-pool" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    )
    diagnostic.mkdir(parents=True, exist_ok=False)
    parser_overlay, parser_record = build_parser_overlay(root, diagnostic / "parser-overlay")
    write_json(diagnostic / "parser_overlay.json", parser_record)
    backend = root / ".runtime/diagnostics/cv2-migration/backend"
    ids = (root / "experiments/_splits/cv_v2/external_dev_ids.txt").read_text().splitlines()
    if variant == "recovery-v1":
        from gemma4_agent.harnesses.kaggle_recovery import build_recovery

        candidates = [
            build_recovery(root, method, diagnostic / "candidates" / method) for method in METHODS
        ]
    else:
        candidates = [
            build_kaggle(
                root, method, diagnostic / "candidates" / method, budget_profile=budget_profile
            )
            for method in METHODS
        ]
    fixture, fixture_id = create_fixture(diagnostic / "technical-fixture")
    probes = []
    pending = []
    for method, candidate in zip(METHODS, candidates, strict=True):
        probe = diagnostic / "probes" / method
        prepare(
            root,
            probe,
            candidate,
            [fixture_id],
            backend,
            diagnostic=True,
            fixture=fixture,
            parser_overlay=parser_overlay,
        )
        old = reuse_probes / "probes" / method if reuse_probes is not None else None
        if old is not None and reusable_probe(old, probe, fixture_id):
            probes.append(old)
        else:
            probes.append(probe)
            pending.append(probe)
    servers, startup_s = start_servers(root, diagnostic, base_port, parser_overlay)
    ports = list(range(base_port, base_port + 4))
    runs: list[Path] = []
    try:
        if profile_request is not None:
            from gemma4_agent.evaluation.throughput import benchmark

            asyncio.run(benchmark(diagnostic, profile_request, ports))
        write_json(
            diagnostic / "pool.json",
            {
                "pid": os.getpid(),
                "servers": [
                    {"gpu": g, "port": p, "pid": s.process.pid}
                    for g, p, s in zip([4, 5, 6, 7], ports, servers, strict=True)
                ],
                "workers_per_gpu": workers_per_gpu,
                "max_num_seqs": 64,
                "startup_s": startup_s,
                "status": "compatibility",
                "controller_health_policy": HEALTH_POLICY,
            },
        )
        asyncio.run(
            jobs(
                root,
                pending,
                [fixture_id],
                ports,
                workers_per_gpu,
                startup_s=startup_s,
                diagnostic=True,
            )
        )
        for probe in probes:
            row = json.loads((probe / "artifacts" / fixture_id / "observation.json").read_text())
            if (
                row["n_model_calls"] < 1
                or row["n_tool_calls"] < 1
                or row["http_sampling_errors"]
                or not row["l4_clock_complete"]
                or row["outcome"] in {"agent_error", "env_error", "timeout"}
                or not row["resolved"]
            ):
                raise ValueError(
                    f"Kaggle compatibility gate failed: {probe.name}; no research series launched"
                )
        with (root / ".runtime/harness-registration.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            number = max(
                int(p.name.split("_")[1])
                for p in (root / "experiments").iterdir()
                if p.name != "_splits" and p.is_dir()
            )
            for method, candidate, probe in zip(METHODS, candidates, probes, strict=True):
                number += 1
                run = (
                    root
                    / "experiments"
                    / f"{datetime.now(UTC):%Y-%m-%d}_{number:03d}_{method}-{'recovery-v1-' if variant == 'recovery-v1' else ''}kaggle-cv2"
                )
                prepare(
                    root,
                    run,
                    candidate,
                    ids,
                    backend,
                    diagnostic=False,
                    parser_overlay=parser_overlay,
                )
                shutil.copy2(
                    probe / "artifacts" / fixture_id / "observation.json",
                    run / "artifacts/compatibility.json",
                )
                runs.append(run)
                index = root / "experiments/README.md"
                divider = "|---|---|---:|---|---|\n"
                text = index.read_text()
                if text.count(divider) != 1:
                    raise ValueError("Ambiguous research run index table")
                row = f"| [{run.name}]({run.name}/experiment.md) | cv_v2 external317, Kaggle ADK | 317 planned | — | planned |\n"
                index.write_text(text.replace(divider, divider + row))
        pool_state = json.loads((diagnostic / "pool.json").read_text())
        write_json(
            diagnostic / "pool.json",
            pool_state
            | {
                "status": "research",
                "research_started_at_utc": timestamp(),
                "experiments": [str(run) for run in runs],
                "planned_observations": len(runs) * len(ids),
            },
        )
        for run in runs:
            state = json.loads((run / "metrics.json").read_text())
            write_json(
                run / "metrics.json",
                state | {"status": "running", "started_at_utc": timestamp()},
            )
        asyncio.run(
            jobs(root, runs, ids, ports, workers_per_gpu, startup_s=startup_s, diagnostic=False)
        )
        for run in runs:
            with (run / "experiment.md").open("a") as stream:
                stream.write(
                    "\nCompleted external317 measurements: [metrics.json](metrics.json). Candidate selection and real L4 qualification remain pending.\n"
                )
        write_json(
            diagnostic / "pool.json",
            json.loads((diagnostic / "pool.json").read_text())
            | {"status": "done", "finished_at_utc": timestamp()},
        )
    except BaseException as error:
        write_json(
            diagnostic / "failure.json",
            {"error": f"{type(error).__name__}: {error}", "at_utc": timestamp()},
        )
        if (diagnostic / "pool.json").is_file():
            write_json(
                diagnostic / "pool.json",
                json.loads((diagnostic / "pool.json").read_text())
                | {"status": "aborted", "finished_at_utc": timestamp()},
            )
        for run in runs:
            state = json.loads((run / "metrics.json").read_text())
            if state["status"] != "done":
                state.update(
                    status="aborted", incomplete=True, decision="inconclusive", error=str(error)
                )
                write_json(run / "metrics.json", state)
        raise
    finally:
        for server in servers:
            server.stop()
