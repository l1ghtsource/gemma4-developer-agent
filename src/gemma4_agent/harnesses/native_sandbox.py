import asyncio
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

from scripts.runtime.research_state import write_json


def solver_input(
    task: Any, plan: dict[str, Any], run: Path, container_id: str, image: str, api_base: str
) -> dict[str, Any]:
    """Whitelist native inputs; evaluator labels and patches never enter a worker request."""
    connector = plan["native_connector"]
    result = {
        "schema_version": "native_solver_input_v1",
        "method": plan["method"],
        "source": str(run / "config/upstream"),
        "upstream_config": str(run / "config/upstream" / connector["upstream_config"]),
        "container_id": container_id,
        "image": image,
        "api_base": api_base,
        "model_name": connector["model_name"],
        "instance_id": task.instance_id,
        "problem_statement": task.problem_statement,
    }
    if connector.get("context_policy") is not None:
        result["context_policy"] = connector["context_policy"]
    if connector.get("gemma_reasoning_bridge"):
        result["gemma_reasoning_bridge"] = True
    if connector.get("agentless_context_policy") is not None:
        result["agentless_context_policy"] = connector["agentless_context_policy"]
    if connector.get("provider_budget_policy") is not None:
        result["provider_budget_policy"] = connector["provider_budget_policy"]
    if connector.get("qwen_context_policy") is not None:
        result["qwen_context_policy"] = connector["qwen_context_policy"]
    for key in ("qwen_goal_policy", "opencode_window_policy"):
        if connector.get(key) is not None:
            result[key] = connector[key]
    if connector.get("swe_environment_policy") is not None:
        result["swe_environment_policy"] = connector["swe_environment_policy"]
    if connector.get("repograph_context_policy") is not None:
        result["repograph_context_policy"] = connector["repograph_context_policy"]
    if plan["method"] == "live-swe-agent":
        result["backend_source"] = str(run / "config/backend")
    if plan["method"] == "swe-agent":
        result.update(
            rex_site=str(run / "config/assets/rex-site"),
            tool_wheels=str(run / "config/assets/tool-wheels"),
            tokenizer_path=str(run / "config/model-tokenizer.json"),
        )
    if plan["method"] == "agentless":
        result.update(
            visible_extra_site=str(run / "config/assets/visible-extras"),
            repo=task.repo,
            base_commit=task.base_commit,
            tokenizer_path=str(run / "config/model-tokenizer.json"),
        )
    if plan["method"] == "repograph-agentless":
        result.update(
            repo=task.repo,
            base_commit=task.base_commit,
            repograph_agent_assets=str(run / "config/assets/repograph-agentless-runtime"),
            repograph_graph_assets=str(run / "config/assets/repograph-runtime"),
            tokenizer_path=str(run / "config/model-tokenizer.json"),
        )
    if plan["method"] == "qwen-code":
        result["qwen_archive"] = str(run / "config/assets/qwen-code/qwen-code-linux-x64.tar.gz")
    if plan["method"] == "opencode":
        assets = run / "config/assets/opencode"
        result["opencode_archive"] = str(assets / "opencode-linux-x64.tar.gz")
        result["opencode_ripgrep"] = str(assets / "rg")
    if plan["method"] == "openhands":
        payload = run / "config/assets/openhands"
        result.update(
            repo=task.repo,
            openhands_site=str(payload / "site"),
            tokenizer_path=str(run / "config/model-tokenizer.json"),
        )
        for name, commit in connector["openhands_sources"].items():
            result[name + "_bundle"] = str(payload / (name + ".bundle"))
            result[name + "_commit"] = commit
    return result


async def native_phase_one(
    evaluator: Any,
    task: Any,
    snapshot_path: Path,
    task_index: int,
    total_tasks: int,
    *,
    context: Any,
    run: Path,
    attempt: Path,
    api_base: str,
    remaining_s: float,
    base_snapshot_path: Path | None = None,
    patch_path: Path | None = None,
    **kwargs: Any,
) -> tuple[str, str | None, Any]:
    """Keep official task setup and scoring; replace only the solver execution boundary."""
    from adk_eval_core.tracing import SessionTrace  # ty: ignore[unresolved-import]
    from swegemma.harness.container_setup import (  # ty: ignore[unresolved-import]
        extract_snapshot,
        install_editable_package,
        install_test_dependencies,
        setup_baseline_commit,
        setup_container_wheels,
        setup_git_exclude,
        setup_workspace_test_config,
    )
    from swegemma.sandbox import (  # ty: ignore[unresolved-import]
        sandbox_exec,
        sandbox_start,
        sandbox_stop,
    )

    plan = json.loads((run / "run.json").read_text())
    trace = SessionTrace()
    trace.start()
    start = time.perf_counter()
    container_id = await sandbox_start(evaluator.sandbox)
    context.docker = evaluator.sandbox
    context.container_id = container_id
    process = None
    native_result: dict[str, Any] = {}
    try:
        operations = [
            (setup_container_wheels, (evaluator.sandbox, container_id, evaluator.config), {}),
            (
                extract_snapshot,
                (evaluator.sandbox, container_id, snapshot_path),
                {"base_snapshot_path": base_snapshot_path, "patch_path": patch_path},
            ),
            (setup_git_exclude, (evaluator.sandbox, container_id), {}),
            (install_editable_package, (evaluator.sandbox, container_id), {}),
            (
                install_test_dependencies,
                (evaluator.sandbox, container_id, task.repo),
                {"config": evaluator.config},
            ),
            (setup_workspace_test_config, (evaluator.sandbox, container_id), {"repo": task.repo}),
            (setup_baseline_commit, (evaluator.sandbox, container_id, "baseline"), {}),
        ]
        for function, args, named in operations:
            await asyncio.to_thread(function, *args, **named)
        link = await sandbox_exec(evaluator.sandbox, container_id, "ln -s /workspace /testbed")
        if link.exit_code:
            raise RuntimeError("Unable to expose the native /testbed workspace")
        connector = plan["native_connector"]
        native_output = attempt / "native"
        native_output.mkdir()
        request = solver_input(task, plan, run, container_id, evaluator.config.image, api_base)
        request_path = native_output / "input.json"
        write_json(request_path, request, exclusive=True)
        environment = os.environ.copy()
        wrapper = run / "config/wrapper"
        environment["PYTHONPATH"] = str(wrapper / "src") + os.pathsep + str(wrapper)
        environment["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        environment["HF_HUB_OFFLINE"] = "1"
        context.start_agent_session()
        budget = remaining_s - (time.perf_counter() - start)
        if budget <= 0:
            raise TimeoutError("Native batch runtime budget exhausted during setup")
        with (native_output / "worker.log").open("w") as stream:
            process = await asyncio.create_subprocess_exec(
                connector["worker_python"],
                "-m",
                "scripts.harnesses.native_worker",
                "--input",
                str(request_path),
                "--output",
                str(native_output),
                cwd=native_output,
                env=environment,
                stdout=stream,
                stderr=stream,
                start_new_session=True,
            )
            await asyncio.wait_for(process.wait(), timeout=budget)
        result_path = native_output / "result.json"
        if result_path.exists():
            native_result = json.loads(result_path.read_text())
        else:
            native_result = {"patch": "", "error": f"Native worker exited {process.returncode}"}
        context.tool_calls_used = native_result.get("n_tool_calls", 0)
        context.llm_calls_used = native_result.get("n_model_calls", 0)
        return native_result.get("patch", ""), native_result.get("error"), trace
    except TimeoutError:
        return "", "Native batch runtime budget exhausted (timeout)", trace
    finally:
        context.stop_agent_session()
        if process is not None and process.returncode is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
        try:
            if plan["method"] == "openhands":
                from gemma4_agent.harnesses.native_openhands import release_owned_runtime

                await asyncio.to_thread(release_owned_runtime, attempt / "native")
        finally:
            await sandbox_stop(evaluator.sandbox, container_id)
            write_json(attempt / "phase_one.json", {"wall_s": time.perf_counter() - start})
