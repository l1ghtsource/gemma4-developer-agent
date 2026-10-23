import asyncio
import functools
import inspect
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from gemma4_agent.trajectories.contracts import CollectionConfig, append_json, digest, write_json
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.sandbox import NativeSandbox

TOOLS = (
    "run_command",
    "read_file",
    "edit_file",
    "write_file",
    "get_status",
    "submit_patch",
    "get_code_neighbors",
    "search_similar_code",
)


def literal_teaching_instruction(
    template: str, private_teaching: str
) -> Callable[[Any], Awaitable[str]]:
    """Resolve policy placeholders once, then append private source as literal data."""

    async def instruction(readonly_context: Any) -> str:
        from google.adk.utils.instructions_utils import (  # ty: ignore[unresolved-import]
            inject_session_state,
        )

        resolved = await inject_session_state(template, readonly_context)
        return resolved + "\n\n" + private_teaching

    # ADK instruction providers bypass a second session-state injection. Literal patch
    # braces and public-check dictionaries must never become template placeholders.
    return instruction


def context(
    config: CollectionConfig,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    directory: Path,
    *,
    teacher: bool,
) -> Any:
    from swegemma.budget import EvaluationBudget, HarnessLimits  # ty: ignore[unresolved-import]
    from swegemma.context import SwegemmaContext  # ty: ignore[unresolved-import]

    seconds = config.teacher_seconds if teacher else config.student.virtual_l4_seconds
    ctx = SwegemmaContext(
        docker_manager=sandbox,
        container_id=container,
        task=SimpleNamespace(**task),
        problem_statement=task["problem_statement"],
        repo=task["repo"],
        graph_dir=str(directory / "no-graphs"),
        embeddings_dir=str(directory / "no-embeddings"),
        budget=EvaluationBudget(
            time_minutes=seconds / 60,
            tool_calls=config.teacher_tool_calls if teacher else config.student.tool_calls,
            turns=config.teacher_turns if teacher else config.student.turns,
        ),
        harness=HarnessLimits(
            command_timeout_seconds=config.teacher_command_seconds
            if teacher
            else config.student.command_seconds,
        ),
    )
    ctx.start_agent_session()
    return ctx


def instrument_tools(
    ctx: Any,
    directory: Path,
    *,
    guarded_file_tools: bool = False,
    guarded_source_edits: bool = False,
    guarded_arguments: bool = False,
) -> dict[str, Any]:
    if guarded_source_edits and not guarded_file_tools:
        raise ValueError("Source edit guards require the public file-write contract")
    functions = ctx.create_tools()
    wrapped = {}
    for name in TOOLS:
        function = functions[name]

        def bind(function: Any, name: str) -> Any:
            @functools.wraps(function)
            def invoke(*args: Any, **kwargs: Any) -> Any:
                started = time.monotonic()
                guarded = False
                unread = False
                binding_error = None
                if guarded_arguments:
                    try:
                        inspect.signature(function).bind(*args, **kwargs)
                    except TypeError as exc:
                        binding_error = str(exc)
                if guarded_file_tools and name in {"edit_file", "write_file"}:
                    from gemma4_agent.trajectories.tool_guards import (
                        denied_write,
                        protected_write_path,
                    )

                    arguments = (
                        inspect.signature(function).bind(*args, **kwargs).arguments
                        if binding_error is None
                        else {}
                    )
                    guarded = binding_error is None and protected_write_path(
                        arguments.get("filepath")
                    )
                    if (
                        binding_error is None
                        and guarded_source_edits
                        and name == "edit_file"
                        and not guarded
                    ):
                        from gemma4_agent.trajectories.tool_guards import edit_anchor_observed

                        ledger_path = directory / "tools.jsonl"
                        prefix = (
                            list(map(json.loads, ledger_path.read_text().splitlines()))
                            if ledger_path.exists()
                            else []
                        )
                        unread = not edit_anchor_observed(dict(arguments), prefix)
                if binding_error:
                    budget_error = ctx.check_budget()
                    result = (
                        json.loads(budget_error)
                        if budget_error
                        else {
                            "status": "error",
                            "error_type": "ArgumentsInvalid",
                            "error_message": (
                                f"No tool function executed. Invalid arguments for {name}: "
                                + binding_error
                                + ". Declared parameters: "
                                + ", ".join(inspect.signature(function).parameters)
                            ),
                        }
                    )
                elif unread:
                    from gemma4_agent.trajectories.tool_guards import denied_edit

                    result = denied_edit(ctx, dict(arguments))
                else:
                    result = (
                        denied_write(ctx, arguments.get("filepath"))
                        if guarded
                        else function(*args, **kwargs)
                    )
                append_json(
                    directory / "tools.jsonl",
                    {
                        "tool": name,
                        "arguments": kwargs,
                        "positional": args,
                        "result": result,
                        "wall_s": time.monotonic() - started,
                        "origin": "public_argument_guard"
                        if binding_error
                        else "public_file_write_guard"
                        if guarded
                        else "public_source_edit_guard"
                        if unread
                        else "executed_in_fresh_native_container",
                    },
                )
                return result

            if guarded_arguments:
                invoke.__doc__ = (invoke.__doc__ or "") + (
                    "\nPublic argument guard: unsupported or missing required arguments return "
                    "ArgumentsInvalid without executing the function; refusals count as tool calls. "
                    "Use the declared parameter names and retry after the actual error."
                )
            if guarded_source_edits and name == "edit_file":
                invoke.__doc__ = (invoke.__doc__ or "") + (
                    "\nPublic source guard: read_file must display the complete literal old_string "
                    "before editing. Unread anchors return SourceNotObserved without changing the "
                    "file; denials count as tool calls. Use short unique observed anchors."
                )

            if guarded_file_tools and name in {"edit_file", "write_file"}:
                invoke.__doc__ = (invoke.__doc__ or "") + (
                    "\nPublic write guard: test paths, configuration/dependency files and external "
                    "paths are read-only. Create checks under /tmp with run_command heredocs. "
                    "Rejected actions still count against the tool budget."
                )
            return invoke

        wrapped[name] = bind(function, name)
    return wrapped


def initial_prompt(task: dict[str, Any], ctx: Any) -> str:
    from swegemma.harness.agent_runner import build_agent_prompt  # ty: ignore[unresolved-import]

    return build_agent_prompt(
        SimpleNamespace(**task),
        SimpleNamespace(budget=ctx.budget, harness=ctx.harness),
        enable_sandbox_testing=True,
        declared_tools=TOOLS,
    )


def student_budget_guidance(config: CollectionConfig) -> str:
    """Expose real student budgets initially while preserving the larger teacher solve caps."""
    guidance = (
        "\nStudent export constraints (separate from the large teacher solve budget):\n"
        + json.dumps(config.student.model_dump(), sort_keys=True)
        + "\nPlan purposeful bounded source reads and checks from the start. Aim for at most "
        + str(int(min(config.student.context_tokens, config.student.sequence_tokens) * 0.8))
        + " Gemma tokens in the complete action/observation sequence, leaving headroom below the "
        "hard limit. This is planning guidance, not a teacher cutoff: take necessary steps for "
        "correctness. Tool observations are real and cannot later be rewritten or cropped. "
        "Retaining every required source/check/recovery dependency may make a verbose original "
        "impossible to compress. Prefer short unique anchors, useful bounded excerpts and compact "
        "assertion output; avoid repeated whole-file reads and redundant checks.\n"
    )
    if config.rationale_mode == "causal_reasoning":
        guidance += (
            "The exported student trace includes substantive reasoning before each action. "
            f"Reasoning, tool arguments and final answer share the {config.student.generated_tokens} generated-token budget. "
            f"Aim for at most {int(config.student.generated_tokens * 0.6)} tokens of action arguments, leaving roughly {int(config.student.generated_tokens * 0.3)} for reasoning "
            "and a factual final answer. Preserve every necessary source/check dependency; "
            "prefer focused paths of12 to24 actions and concise check output, never a patch-only recipe.\n"
        )
    return guidance


async def solve(
    config: CollectionConfig,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    policy: Path,
    directory: Path,
    *,
    private_teaching: str | None = None,
) -> dict[str, Any]:
    if config.teacher_protocol != "glm_vllm":
        raise ValueError("DeepSeek native reasoning requires the direct captured public rollout")
    sampling = yaml.safe_load((policy / "configs/sampling.yaml").read_text())
    if sampling["max_output_tokens"] != config.teacher_output_tokens:
        raise ValueError("Teacher sampling does not match the registered output budget")
    from adk_submission import ModelRegistry, compile_submission  # ty: ignore[unresolved-import]
    from google.adk.agents.run_config import RunConfig  # ty: ignore[unresolved-import]
    from google.adk.apps import App  # ty: ignore[unresolved-import]
    from google.adk.apps._configs import EventsCompactionConfig  # ty: ignore[unresolved-import]
    from google.adk.apps.llm_event_summarizer import (  # ty: ignore[unresolved-import]
        LlmEventSummarizer,
    )
    from google.adk.models.lite_llm import LiteLlm  # ty: ignore[unresolved-import]
    from google.adk.runners import Runner  # ty: ignore[unresolved-import]
    from google.adk.sessions import InMemorySessionService  # ty: ignore[unresolved-import]
    from google.genai import types  # ty: ignore[unresolved-import]
    from openai import AsyncOpenAI

    class SharedClient(AsyncOpenAI):
        def __deepcopy__(self, memo: dict[int, Any]) -> "SharedClient":
            memo[id(self)] = self
            return self

    capture = ProviderCapture(directory)
    ctx = context(config, sandbox, container, task, directory, teacher=True)
    functions = instrument_tools(
        ctx,
        directory,
        guarded_file_tools=config.guarded_file_tools,
        guarded_source_edits=config.guarded_source_edits,
    )
    async with capture.client() as http_client:
        client = SharedClient(
            api_key="EMPTY",
            base_url=config.endpoint,
            http_client=http_client,
            timeout=1900,
            max_retries=0,
        )
        models = ModelRegistry()
        models.register(
            config.model,
            LiteLlm(
                model="openai/" + config.model,
                api_base=config.endpoint,
                api_key="EMPTY",
                client=client,
                timeout=1900,
                num_retries=0,
            ),
        )
        agent = compile_submission(
            submission_dir=policy,
            tool_registry=functions,
            model_registry=models,
        )
        if private_teaching is not None:
            if not isinstance(agent.instruction, str):
                raise ValueError("Privileged rollout requires an explicit string root instruction")
            agent.instruction = literal_teaching_instruction(agent.instruction, private_teaching)
            (directory / "private-teaching.txt").write_text(private_teaching)
        session_service = InMemorySessionService()
        session = await session_service.create_session(
            app_name="teacher_factory",
            user_id="teacher",
            state={
                "problem_description": task["problem_statement"],
                "hints": task.get("hints_text", ""),
            },
        )
        if config.teacher_compaction:

            class SummaryModel(LiteLlm):
                async def generate_content_async(
                    self, llm_request: Any, stream: bool = False
                ) -> Any:
                    llm_request.config = types.GenerateContentConfig(
                        max_output_tokens=config.compaction_output_tokens,
                        temperature=0.1,
                    )
                    async for response in super().generate_content_async(
                        llm_request, stream=stream
                    ):
                        yield response

            class ObservedSummarizer(LlmEventSummarizer):
                def _format_events_for_prompt(self, events: list[Any]) -> str:
                    return json.dumps(
                        [
                            {
                                "author": event.author,
                                "content": event.content.model_dump(mode="json"),
                            }
                            for event in events
                            if event.content
                        ],
                        ensure_ascii=False,
                    )

            summarizer = ObservedSummarizer(
                llm=SummaryModel(
                    model="openai/" + config.model,
                    api_base=config.endpoint,
                    api_key="EMPTY",
                    client=client,
                    timeout=1900,
                    num_retries=0,
                ),
                prompt_template="Summarize this coding session for continuation. Preserve exact original requirements, source paths, verified facts, actual edits, tool failures and unresolved work. Distinguish observed results from hypotheses. Never invent a successful check. Do not rewrite observations as if they were executed again. Keep names, strings, types, callers and defaults exact. Keep concise.\n{conversation_history}",
            )
            app = App(
                name="teacher_factory",
                root_agent=agent,
                events_compaction_config=EventsCompactionConfig(
                    compaction_interval=5,
                    overlap_size=2,
                    token_threshold=config.compaction_threshold,
                    event_retention_size=config.compaction_retention,
                    summarizer=summarizer,
                ),
            )
            runner = Runner(app=app, session_service=session_service)
        else:
            runner = Runner(
                agent=agent, app_name="teacher_factory", session_service=session_service
            )
        error = None
        try:
            async with asyncio.timeout(config.teacher_seconds):
                async for event in runner.run_async(
                    user_id="teacher",
                    session_id=session.id,
                    new_message=types.Content(
                        role="user", parts=[types.Part(text=initial_prompt(task, ctx))]
                    ),
                    run_config=RunConfig(max_llm_calls=config.teacher_turns),
                ):
                    append_json(directory / "events.jsonl", event.model_dump(mode="json"))
                    ctx.handle_adk_event(event, agent_name=agent.name)
                    if ctx.patch_submitted:
                        break
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
        finally:
            ctx.stop_agent_session()
            saved_session = await session_service.get_session(
                app_name="teacher_factory", user_id="teacher", session_id=session.id
            )
            if saved_session is not None:
                write_json(
                    directory / "session-final.json",
                    [event.model_dump(mode="json") for event in saved_session.events],
                )
    patch = ctx.submitted_patch
    if not patch:
        result = sandbox.exec(container, "git add -N . && git diff --binary _swegemma_baseline")
        patch = result.stdout if not result.exit_code else ""
    (directory / "patch.diff").write_text(patch or "")
    workspace_patch_sha256 = None
    if config.guarded_file_tools:
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        raw = sandbox.exec(container, "git diff --binary _swegemma_baseline")
        if raw.exit_code:
            error = error or "PublicWriteViolation: raw workspace diff is unavailable"
        else:
            path = directory / "workspace.diff"
            path.write_text(raw.stdout)
            workspace_patch_sha256 = digest(path)
            try:
                check_workspace_writes(raw.stdout)
            except ValueError as exc:
                error = error or str(exc)
    result = {"submitted": ctx.patch_submitted, "error": error, "provider": capture.summary()}
    if config.guarded_file_tools:
        result["workspace_patch_sha256"] = workspace_patch_sha256
    if capture.calls:
        last = capture.calls[-1]
        response = last["response"]
        result["tools"] = last["request"].get("tools", [])
        result["rollout"] = {
            "final_production_patch": patch,
            "messages": last["request"].get("messages", []),
            "last_response": response.get("choices", [{}])[0].get("message")
            if isinstance(response, dict)
            else None,
            "executed_tools": [
                json.loads(line) for line in (directory / "tools.jsonl").read_text().splitlines()
            ]
            if (directory / "tools.jsonl").exists()
            else [],
            "reasoning_by_call": [
                {
                    "index": call["index"],
                    "reasoning": call["response"]
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("reasoning")
                    or call["response"]
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("reasoning_content"),
                }
                for call in capture.calls
                if isinstance(call["response"], dict)
            ],
        }
    write_json(directory / "solve.json", result)
    return result
