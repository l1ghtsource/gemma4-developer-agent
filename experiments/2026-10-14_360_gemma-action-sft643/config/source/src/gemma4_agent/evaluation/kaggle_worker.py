import asyncio
import importlib.metadata
import json
import logging
import os
import runpy
import time
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.evaluation.budget_overlay import install_unlimited_turns
from gemma4_agent.evaluation.http_observer import HttpObserver
from gemma4_agent.evaluation.l4_clock import L4Clock, install_pacing
from gemma4_agent.harnesses.kaggle_candidates import EVALUATION_BUDGETS
from scripts.runtime.research_state import classify_result, write_json


async def evaluate_job(root: Path, run: Path, iid: str, port: int, backend: Path) -> dict[str, Any]:
    """Run a packaged solver through Andrey's unchanged external validation backend."""
    os.environ.pop("SWE_L4_PACE", None)
    namespace = runpy.run_path(str(backend), run_name="external_validation_backend")
    namespace["_execute"].__globals__["ISOLATE"] = backend.with_name("isolate-shared-locks.sh")
    from adk_submission import (  # ty: ignore[unresolved-import]
        ModelRegistry,
        discover_adapters,
        validate_directory,
    )
    from google.adk.agents.context_cache_config import (  # ty: ignore[unresolved-import]
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from google.adk.apps.llm_event_summarizer import (  # ty: ignore[unresolved-import]
        LlmEventSummarizer,
    )
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from openai import AsyncOpenAI
    from swegemma.config import (  # ty: ignore[unresolved-import]
        EvalConfig,
        EvaluationBudget,
        HarnessLimits,
    )
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]
    from swegemma.evaluate import Evaluator  # ty: ignore[unresolved-import]
    from swegemma.models import load_tasks  # ty: ignore[unresolved-import]
    from swegemma.results import append_task_result  # ty: ignore[unresolved-import]

    plan = json.loads((run / "run.json").read_text())
    from gemma4_agent.evaluation.external_split import digest

    for relative, expected in plan["input_hashes"].items():
        if digest(run / relative) != expected:
            raise ValueError("Immutable run input changed: " + relative)
    if plan.get("evaluation_sdk_sha256"):
        for name in ("swegemma", "adk-submission", "adk-eval-core"):
            if importlib.metadata.version(name) != plan["harness"][name]:
                raise ValueError("Worker evaluation SDK differs from registration: " + name)
    if digest(Path(plan["sandbox_uv"]["path"])) != plan["sandbox_uv"]["sha256"]:
        raise ValueError("Pinned sandbox uv changed")
    output = run / "artifacts" / iid
    output.mkdir(exist_ok=False)
    task_file = output / "evaluator_task.jsonl"
    validation_data = Path(plan["validation_data"])
    lines = (validation_data / "tasks.jsonl").read_text().splitlines()
    line = next(line for line in lines if json.loads(line)["instance_id"] == iid)
    task_file.write_text(line + "\n")
    task = load_tasks(task_file)[0]
    submission = run / "config/submission"
    validate_directory(submission)
    budgets = yaml.safe_load((submission / "eval_config.yaml").read_text())["evaluation"]
    if budgets != EVALUATION_BUDGETS[plan["effective_config"]["budget_profile"]]:
        raise ValueError("Effective evaluation budgets differ from the registered profile")
    plan = json.loads((run / "run.json").read_text())
    audit = HttpObserver(
        output,
        plan["effective_config"]["sampling"],
        LlmEventSummarizer._DEFAULT_PROMPT_TEMPLATE.split("{conversation_history}")[0],
        plan["effective_config"].get("stage_sampling"),
    )
    http_client = audit.client()

    class SharedProviderClient(AsyncOpenAI):
        def __deepcopy__(self, memo: dict[int, Any]) -> "SharedProviderClient":
            # The compiler clones model config; this worker intentionally shares one live connection.
            memo[id(self)] = self
            return self

    provider_client = SharedProviderClient(
        api_key="EMPTY",
        base_url=f"http://127.0.0.1:{port}/v1",
        http_client=http_client,
        timeout=1900,
        max_retries=0,
    )
    models = ModelRegistry()
    alias = "gemma-4-31b-it-qat-w4a16-ct"
    models.register(
        alias,
        LiteLlm(
            model="openai/" + alias,
            api_base=f"http://127.0.0.1:{port}/v1",
            api_key="EMPTY",
            client=provider_client,
            timeout=1900,
            num_retries=0,
        ),
    )
    adapters = discover_adapters(str(submission))
    declared = plan.get("declared_adapters", [])
    if sorted(adapters.adapters) != declared:
        raise ValueError("Candidate adapters differ from the frozen registration")
    for name in declared:
        models.register(
            name,
            LiteLlm(
                model="openai/" + name,
                api_base=f"http://127.0.0.1:{port}/v1",
                api_key="EMPTY",
                client=provider_client,
                timeout=1900,
                num_retries=0,
            ),
        )
    clock = L4Clock()
    skill_clock = plan["effective_config"].get("skill_executor_clock", "stock_h200_wall")
    if skill_clock not in {"stock_h200_wall", "virtual_l4_task_origin_v1"}:
        raise ValueError("Unknown registered skill-executor clock")
    install_pacing(clock, pace_skill_deadline=skill_clock == "virtual_l4_task_origin_v1")
    config = EvalConfig(
        tasks_path=task_file,
        snapshots_dir=validation_data / "snapshots",
        results_dir=output / "evaluator",
        submission_dir=submission,
        models=models,
        adapter_manifest=adapters,
        budget=EvaluationBudget(
            time_minutes=budgets["max_time_minutes"],
            tool_calls=budgets["max_tool_calls"],
            turns=budgets["max_turns"],
        ),
        harness=HarnessLimits(command_timeout_seconds=budgets["timeout_seconds"]),
        sandbox="subprocess",
        display_mode="quiet",
        graph_dir=str(output / "no-graphs"),
        embeddings_dir=str(output / "no-embeddings"),
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
    )
    budget_override = install_unlimited_turns()
    if budget_override != plan["budget_overlay"]:
        raise ValueError("Pinned budget overlay changed")
    evaluator = Evaluator(config)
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
    phase = {"real_s": 0.0}
    original = evaluator._run_agent_sandbox

    async def timed(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return await original(*args, **kwargs)
        finally:
            phase["real_s"] = time.perf_counter() - started

    evaluator._run_agent_sandbox = timed
    started = time.perf_counter()
    handler = logging.FileHandler(output / "execution.log")
    logging.getLogger().addHandler(handler)
    try:
        result = await evaluator.evaluate_task(task, context=context)
        raw = result.model_dump(mode="json", exclude={"trace"})
        append_task_result(result, config.results_dir, [result])
        outcome, bucket = classify_result(raw)
        write_json(output / "result.json", raw, exclusive=True)
        row = {
            "instance_id": iid,
            "repo": task.repo,
            "base_commit": task.base_commit,
            "seed": None,
            "replicate_id": 0,
            "resolved": bool(raw["resolved"]),
            "outcome": outcome,
            "failure_bucket": bucket,
            "env_healthy": None,
            "health_status": "Andrey inherited gold/null screening; strict health not reaudited",
            "n_tool_calls": raw.get("tool_calls", 0),
            "agent_wall_s": context.agent_elapsed_seconds
            if context.agent_start_time is not None
            else 0.0,
            "phase1_h200_wall_s": phase["real_s"],
            "phase1_l4_virtual_s": clock.elapsed(phase["real_s"]),
            "total_h200_wall_s": time.perf_counter() - started,
            "l4_clock_complete": clock.complete,
            "n_model_calls": len(clock.calls),
            "input_tokens": sum(c["prompt_tokens"] for c in clock.calls),
            "output_tokens": sum(c["output_tokens"] for c in clock.calls),
            "error": raw.get("error_message"),
            "http_sampling_errors": audit.errors,
            "scorer_path": str((output / "result.json").relative_to(run)),
            "pool_port": port,
        }
        write_json(
            output / "l4_clock.json",
            {
                "formula": {"out": 0.0289, "new": 0.00069, "ctx": 0.000055},
                "complete": clock.complete,
                "calls": clock.calls,
            },
            exclusive=True,
        )
        write_json(
            output / "runtime.json",
            {
                "packages": {
                    n: importlib.metadata.version(n)
                    for n in ("swegemma", "adk-submission", "adk-eval-core", "google-adk")
                },
                "budget": str(config.budget),
                "harness": str(config.harness),
                "budget_overlay": budget_override,
                "skill_executor_clock": skill_clock,
            },
            exclusive=True,
        )
        if audit.errors:
            raise ValueError("Effective HTTP sampling verification failed")
        write_json(output / "observation.json", row, exclusive=True)
        return row
    finally:
        evaluator.sandbox.cleanup_all()
        await provider_client.close()
        logging.getLogger().removeHandler(handler)
        handler.close()


def worker(root: Path, run: Path, iid: str, port: int, backend: Path) -> None:
    asyncio.run(evaluate_job(root, run, iid, port, backend))
