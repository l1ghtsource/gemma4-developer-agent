import ast
import asyncio
import gzip
import io
import json
import re
import tokenize
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from gemma4_agent.trajectories.agent import context, instrument_tools
from gemma4_agent.trajectories.budgeted_completion import (
    CompletionControl,
    CompletionPhase,
    completion_phase,
    require_phase_response,
)
from gemma4_agent.trajectories.budgets import (
    check_limits,
    gemma_messages,
    tokens,
    training_encoding,
)
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactAction,
    CompactPlan,
    StrictRecord,
    write_json,
)
from gemma4_agent.trajectories.native_preparation import NativePreparationProfile
from gemma4_agent.trajectories.provider import ProviderCapture, teacher_client
from gemma4_agent.trajectories.sandbox import NativeSandbox, check_replay_tool_error
from gemma4_agent.trajectories.structured import parse_stage_record
from gemma4_agent.trajectories.teacher_protocol import (
    require_teacher_options,
    teacher_options,
    teacher_request_tokens,
)
from gemma4_agent.trajectories.teaching_hints import (
    TeachingHint,
    TeachingMode,
    hint_mode,
    require_hint_task,
    teacher_generation_messages,
)
from gemma4_agent.trajectories.thought_retention import ThoughtRetention


class NaturalSettings(StrictRecord):
    schema_version: Literal["natural_reasoning_factory_v1"] = "natural_reasoning_factory_v1"
    public_attempts: int = Field(default=3, ge=1, le=6)
    response_tokens: int = Field(default=2048, ge=256, le=8192)
    actor_temperature: float = Field(default=0.2, ge=0, le=2)
    actor_top_p: float | None = Field(default=None, gt=0, le=1)
    reasoning_effort: Literal["low", "high", "max"] = "high"
    reasoning_allocation: Literal["fixed", "observation_adaptive"] = "fixed"
    response_candidates: int = Field(default=1, ge=1, le=4)
    factual_response_selection: bool = False
    factual_review_granularity: Literal["trajectory", "message"] = "trajectory"
    independent_evidence_brief: bool = False
    independent_assertion_review: bool = False
    independent_prefix_scope: bool = False
    public_review_context: Literal["messages_only", "actor_tools_v1"] = "messages_only"
    native_preparation_profile: NativePreparationProfile = "legacy"
    thought_retention: ThoughtRetention = "all"
    protect_documented_options: bool = False
    attempt_seconds: int = Field(default=3600, ge=60, le=7200)
    minimum_reasoning_characters: int = Field(default=0, ge=0, le=120)
    minimum_trajectory_reasoning_tokens: int = Field(default=64, ge=1, le=512)
    teaching_mode: TeachingMode = "unassisted"
    completion_control: CompletionControl = "ordinary"

    @model_validator(mode="after")
    def require_causal_assertion_scope(self) -> "NaturalSettings":
        if self.teaching_mode != "unassisted" and self.response_candidates != 1:
            raise ValueError("Guided teaching currently requires single-response generation")
        if self.thought_retention != "all" and self.teaching_mode != "reference_solution":
            raise ValueError("Private-narration omission requires full-reference teaching")
        if self.independent_assertion_review and self.factual_review_granularity != "message":
            raise ValueError("Independent assertion review requires per-message factual scopes")
        if self.completion_control != "ordinary" and (
            self.teaching_mode != "unassisted"
            or self.response_candidates != 1
            or self.thought_retention != "all"
            or self.response_tokens != 4096
            or self.factual_response_selection
        ):
            raise ValueError("Budgeted blind completion requires one unassisted4096-token response")
        return self


class ObligationVerdict(StrictRecord):
    issue_start_line: int = Field(ge=1)
    issue_end_line: int = Field(ge=1)
    status: Literal["fulfilled", "explicitly_optional", "unfulfilled", "unverified"]
    evidence_message_indices: list[int]
    explanation: str = Field(min_length=10, max_length=1200)


class NaturalTraceVerdict(StrictRecord):
    decision: Literal["accept", "reject"]
    obligations: list[ObligationVerdict] = Field(min_length=1, max_length=64)
    reasoning_matches_actions: bool
    reasoning_is_substantive: bool
    observed_claims_supported: bool
    checks_meaningful: bool
    checks_not_weakened_to_match_implementation: bool
    no_solution_extraction: bool
    problems: list[Annotated[str, Field(min_length=1, max_length=1200)]] = Field(max_length=64)


def public_prefix(task: dict[str, Any], policy: str) -> list[dict[str, Any]]:
    """Construct the entire solver input without reference, hints or prior trajectories."""
    return [
        {"role": "system", "content": policy},
        {
            "role": "user",
            "content": "Repository: "
            + task["repo"]
            + "\n\nOriginal issue:\n"
            + task["problem_statement"],
        },
    ]


def public_tool_declarations(functions: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive schemas from the actual public SDK tools, without reading an expert trace."""
    from google.adk.models.lite_llm import (  # ty: ignore[unresolved-import]
        _function_declaration_to_tool_param,
    )
    from google.adk.tools import FunctionTool  # ty: ignore[unresolved-import]

    declarations = []
    for function in functions.values():
        declaration = FunctionTool(function)._get_declaration()
        if declaration is None:
            raise ValueError("Public SDK function has no declaration")
        declarations.append(_function_declaration_to_tool_param(declaration))
    return declarations


def check_observation_claims(prefix: list[dict[str, Any]], message: dict[str, Any]) -> None:
    """Reject narrow known false-proof patterns; this is not a complete semantic checker."""
    from gemma4_agent.trajectories.factual import public_strings
    from gemma4_agent.trajectories.history_reads import check_history_action

    check_history_action(message)
    available = "\n".join(
        value for m in prefix if m["role"] in {"user", "tool"} for value in public_strings(m)
    )
    text = message.get("reasoning_content", "") + "\n" + message.get("content", "")
    for block in re.finditer(r"```(?:python|py)?\s*\n(.*?)```", text, re.S):
        introduction = text[: block.start()].rstrip().rsplit("\n\n", 1)[-1]
        if not re.search(r"\b(?:CPython|stdlib|standard library)\b", introduction, re.I):
            continue
        if re.search(
            r"\b(?:pseudocode|hypothetical|proposed implementation)\b", introduction, re.I
        ):
            continue
        if block[1].strip() not in available:
            raise ValueError("Quoted standard-library implementation has no actual public source")
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not re.search(
            r"\b(?:listing|grep|output|source|file|read|traceback)\b.{0,45}\b(?:shows?|confirms?|defines?|contains?|reveals?)\b",
            sentence,
            re.I,
        ):
            continue
        if re.search(r"\b(?:likely|might|hypothes\w*|could|probably|suggest\w*)\b", sentence, re.I):
            continue
        names = re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-zA-Z0-9]*)+\b", sentence)
        absent = [
            name for name in names if not re.search(r"\b" + re.escape(name) + r"\b", available)
        ]
        if absent:
            raise ValueError(
                "Observed named source claim has no literal public evidence: " + ", ".join(absent)
            )
    commands: dict[str, str] = {}
    lint_error = False
    for prior in prefix:
        for call in prior.get("tool_calls", []):
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if function["name"] == "run_command":
                commands[call["id"]] = arguments.get("command", "")
        if prior["role"] == "tool" and "pylint" in commands.get(prior.get("tool_call_id", ""), ""):
            lint_error = bool(
                re.search(r"\bE\d{4}:|No module named ['\"]?pylint", prior.get("content", ""))
            )
    if lint_error and re.search(r"\bpylint\b.{0,35}\b(?:passed|passes|green)\b", text, re.I):
        raise ValueError("Pylint success claim contradicts the latest actual pylint error")


def normalize_response(
    payload: dict[str, Any], available_tools: set[str], *, final: bool, minimum_reasoning: int
) -> dict[str, Any]:
    """Preserve the actual generated reasoning and action; never synthesize missing text."""
    choices = payload.get("choices", [])
    if len(choices) != 1 or choices[0].get("finish_reason") == "length":
        raise ValueError("Public solver response is missing or truncated")
    raw = choices[0]["message"]
    if (
        raw.get("reasoning_content") is not None
        and raw.get("reasoning") is not None
        and raw["reasoning_content"] != raw["reasoning"]
    ):
        raise ValueError("Conflicting original native reasoning fields")
    reasoning = raw.get("reasoning_content") or raw.get("reasoning") or ""
    content = raw.get("content") or ""
    calls = raw.get("tool_calls") or []
    if not isinstance(reasoning, str) or not isinstance(content, str):
        raise ValueError("Public solver text fields are not strings")
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning_content"] = reasoning
    if final:
        if calls or not content.strip():
            raise ValueError("Post-submission response must be a real final answer")
        return message
    if len(calls) != 1 or len(reasoning.strip()) < minimum_reasoning:
        raise ValueError("Require one actual tool action with substantive original reasoning")
    call = deepcopy(calls[0])
    function = call["function"]
    if call.get("type") != "function" or function["name"] not in available_tools:
        raise ValueError("Unknown public tool contract")
    arguments = function["arguments"]
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict) or not isinstance(call.get("id"), str):
        raise ValueError("Tool arguments or identifier are invalid")
    function["arguments"] = json.dumps(arguments, ensure_ascii=False)
    message["tool_calls"] = [call]
    return message


def check_trajectory_reasoning(
    tokenizer: Any, messages: list[dict[str, Any]], settings: NaturalSettings
) -> int:
    """Keep genuine reasoning without demanding filler for every navigation action."""
    count = sum(
        len(tokenizer.encode(message.get("reasoning_content", ""), add_special_tokens=False))
        for message in messages
        if message["role"] == "assistant"
    )
    if count < settings.minimum_trajectory_reasoning_tokens:
        raise ValueError("Public trajectory has insufficient actual native reasoning")
    return count


def natural_student_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Transcode actual pre-action text into Gemma without moving it after observations."""
    serialized = gemma_messages(messages)
    transformations = []
    for index, message in enumerate(serialized):
        if message["role"] != "assistant":
            continue
        reasoning = message.get("reasoning_content", "")
        content = message.get("content", "")
        if message.get("tool_calls") and content:
            message["reasoning_content"] = "\n\n".join(t for t in [reasoning, content] if t)
            message["content"] = ""
            transformations.append(
                {
                    "message_index": index,
                    "operation": "pre_action_commentary_to_thought",
                    "native_reasoning_characters": len(reasoning),
                    "pre_action_commentary_characters": len(content),
                }
            )
        elif not message.get("tool_calls") and reasoning:
            transformations.append(
                {
                    "message_index": index,
                    "operation": "final_native_reasoning_template",
                    "native_reasoning_characters": len(reasoning),
                }
            )
    return serialized, transformations


def check_pending_budget(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    message: dict[str, Any],
    tools: list[dict[str, Any]],
    config: CollectionConfig,
    seconds: float,
) -> None:
    """Check an unexecuted action without fabricating a tool result for the tokenizer."""
    prior, _ = natural_student_messages(messages)
    pending, _ = natural_student_messages([*messages, message])
    measured = check_limits(tokenizer, prior, tools, config.student, seconds)
    prompt = tokens(tokenizer, prior, tools, prompt=True)
    sequence = tokens(tokenizer, pending, tools)
    completion = sequence - prompt
    if completion <= 0:
        raise ValueError("Pending completion has no serialized tokens")
    previous = measured["per_request"][-1]["prompt_tokens"] if measured["per_request"] else 0
    new_prompt = prompt - previous if prompt >= previous else prompt
    virtual = (
        measured["virtual_l4_s"] + 0.0289 * completion + 0.00069 * new_prompt + 0.000055 * prompt
    )
    values = {
        "sequence_tokens": (sequence, config.student.sequence_tokens),
        "context_tokens": (sequence, config.student.context_tokens),
        "generated_tokens": (
            measured["generated_tokens"] + completion,
            config.student.generated_tokens,
        ),
        "virtual_l4_s": (virtual, config.student.virtual_l4_seconds),
        "tool_calls": (
            measured["tool_calls"] + len(message.get("tool_calls", [])),
            config.student.tool_calls,
        ),
        "turns": (measured["turns"] + 1, config.student.turns),
    }
    violations = [
        f"{key}: {actual} > {limit}" for key, (actual, limit) in values.items() if actual > limit
    ]
    if violations:
        raise ValueError("Online student budget exceeded: " + "; ".join(violations))


def public_reasoning_effort(
    settings: NaturalSettings, messages: list[dict[str, Any]], *, final: bool
) -> Literal["low", "high", "max"]:
    """Allocate thinking from actual public observations, without expert or verifier feedback."""
    if settings.reasoning_allocation == "fixed":
        return settings.reasoning_effort
    if final or len(messages) <= 2:
        return "low"
    last = messages[-1]
    if last["role"] == "tool":
        result = json.loads(last["content"])
        if isinstance(result, dict) and (
            result.get("status") == "error" or result.get("exit_code", 0) != 0
        ):
            return settings.reasoning_effort
    prior = next((m for m in reversed(messages) if m.get("tool_calls")), None)
    if prior and any(
        call["function"]["name"] in {"read_file", "get_code_neighbors", "search_similar_code"}
        for call in prior["tool_calls"]
    ):
        return settings.reasoning_effort
    return "low"


async def public_rollout(
    config: CollectionConfig,
    settings: NaturalSettings,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    policy: str,
    directory: Path,
    tokenizer: Any,
    *,
    prefix_policy: str | None = None,
    factual_policy: str | None = None,
    teaching_hint: TeachingHint | None = None,
    source_completion_limit: Literal[8192] | None = None,
) -> dict[str, Any]:
    """Generate reasoning jointly with actions online, before observing their results."""
    require_teaching_mode(settings, teaching_hint)
    require_completion_profile(config, settings, source_completion_limit)
    if source_completion_limit is not None and (
        source_completion_limit != 8192 or settings.response_candidates != 1
    ):
        raise ValueError("Source completion cap requires8192 tokens and one actual response")
    if teaching_hint is not None:
        require_hint_task(teaching_hint, task)
    if settings.response_candidates > 1 and not prefix_policy:
        raise ValueError("Registered response selection requires its public critic policy")
    if settings.factual_response_selection and (
        settings.response_candidates <= 1 or not factual_policy
    ):
        raise ValueError("Factual response selection requires multiple candidates and its policy")
    directory.mkdir(parents=True, exist_ok=False)
    execution_config = config.model_copy(
        update={
            "teacher_seconds": settings.attempt_seconds,
            "teacher_tool_calls": config.student.tool_calls,
            "teacher_turns": config.student.turns,
            "teacher_command_seconds": config.student.command_seconds,
        }
    )
    public_task = {
        key: task[key] for key in ("instance_id", "repo", "base_commit", "problem_statement")
    }
    ctx = context(execution_config, sandbox, container, public_task, directory, teacher=True)
    functions = instrument_tools(
        ctx, directory, guarded_file_tools=True, guarded_source_edits=True, guarded_arguments=True
    )
    tools = public_tool_declarations(functions)
    write_json(directory / "declared-tools.json", tools)
    names = {tool["function"]["name"] for tool in tools}
    if not names or not names <= functions.keys():
        raise ValueError("Declared tools do not match the actual executor")
    messages = public_prefix(public_task, policy)
    capture = ProviderCapture(directory)
    seconds = 0.0
    error = None
    identifiers: set[str] = set()
    try:
        async with (
            teacher_client(capture, config) as client,
            asyncio.timeout(settings.attempt_seconds),
        ):
            for _turn in range(config.student.turns):
                final = bool(ctx.patch_submitted)
                request, phase = source_generation_request(
                    config,
                    settings,
                    messages,
                    tools,
                    capture.calls,
                    final=final,
                    teaching_hint=teaching_hint,
                    source_completion_limit=source_completion_limit,
                )
                if config.teacher_protocol != "glm_vllm":
                    from gemma4_agent.trajectories.teacher_protocol import load_teacher_tokenizer

                    teacher_count = teacher_request_tokens(
                        config, load_teacher_tokenizer(config.teacher_tokenizer), request
                    )
                    if teacher_count + request["max_tokens"] + 1024 > config.teacher_context_tokens:
                        raise ValueError("Complete DeepSeek request exceeds its context reserve")

                def normalize(raw: dict[str, Any], *, final: bool = final) -> dict[str, Any]:
                    return normalize_response(
                        raw,
                        names,
                        final=final,
                        minimum_reasoning=settings.minimum_reasoning_characters,
                    )

                def validate(
                    candidate: dict[str, Any],
                    *,
                    seconds: float = seconds,
                    phase: CompletionPhase | None = phase,
                ) -> None:
                    if phase is not None:
                        require_phase_response(phase, candidate)
                    check_observation_claims(messages, candidate)
                    if settings.protect_documented_options:
                        from gemma4_agent.trajectories.retention import check_table_retention

                        check_table_retention(public_task["problem_statement"], candidate)
                    check_pending_budget(tokenizer, messages, candidate, tools, config, seconds)
                    if any(c["id"] in identifiers for c in candidate.get("tool_calls", [])):
                        raise ValueError("Model reused a tool identifier")

                if settings.response_candidates > 1:
                    from gemma4_agent.trajectories.selection import select_public_response

                    message = await select_public_response(
                        config,
                        client,
                        capture,
                        request,
                        directory / "response-selection" / f"message-{len(messages)}",
                        attempts=settings.response_candidates,
                        message_index=len(messages),
                        normalize=normalize,
                        validate=validate,
                        review_request=lambda candidate: review_request(
                            public_task["problem_statement"],
                            [*messages, candidate],
                            prefix_policy or "",
                            prefix_index=len(messages),
                            actor_tools=tools
                            if settings.public_review_context == "actor_tools_v1"
                            else None,
                        ),
                        factual_prefix=messages if settings.factual_response_selection else None,
                        factual_issue=public_task["problem_statement"],
                        factual_policy=factual_policy or "",
                        independent_evidence_brief=settings.independent_evidence_brief,
                        independent_prefix_scope=settings.independent_prefix_scope,
                        independent_assertion_review=settings.independent_assertion_review,
                    )
                else:
                    response = await client.post(
                        config.endpoint + "/chat/completions", json=request
                    )
                    response.raise_for_status()
                    if source_completion_limit is not None:
                        remaining_source_completion(capture.calls, source_completion_limit)
                    message = normalize(response.json())
                    validate(message)
                if not capture.summary()["usage_complete"]:
                    raise ValueError("Public solver usage is incomplete")
                messages.append(message)
                if final:
                    break
                call = message["tool_calls"][0]
                if call["id"] in identifiers:
                    raise ValueError("Model reused a tool identifier")
                identifiers.add(call["id"])
                function = call["function"]
                result = await asyncio.to_thread(
                    functions[function["name"]], **json.loads(function["arguments"])
                )
                ledger = [
                    json.loads(line)
                    for line in (directory / "tools.jsonl").read_text().splitlines()
                ]
                seconds = sum(row["wall_s"] for row in ledger)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": function["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                write_json(directory / "messages.json", messages)
            else:
                raise ValueError("Public solver turn ceiling reached without final answer")
            if not ctx.patch_submitted or not ctx.submitted_patch:
                raise ValueError("Public solver did not submit a production patch")
            check_trajectory_reasoning(tokenizer, messages, settings)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.stop_agent_session()
        write_json(directory / "messages.json", messages)
        (directory / "patch.diff").write_text(ctx.submitted_patch or "")
        raw = sandbox.exec(container, "git add -N . && git diff --binary _swegemma_baseline")
        (directory / "workspace.diff").write_text(raw.stdout)
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        try:
            if raw.exit_code:
                raise ValueError("Unfiltered public workspace diff is unavailable")
            check_workspace_writes(raw.stdout)
        except ValueError as exc:
            error = error or str(exc)
        summary = {
            "submitted": bool(ctx.patch_submitted),
            "error": error,
            "provider": capture.summary(),
            "tool_wall_s": seconds,
        }
        write_json(directory / "solve.json", summary)
    return summary


def remaining_source_completion(calls: list[dict[str, Any]], limit: Literal[8192]) -> int:
    """Count all actual provider completions, including private thinking, without token conversion."""
    if limit != 8192:
        raise ValueError("Only the registered8192 source completion cap is supported")
    used = 0
    for call in calls:
        response = call.get("response")
        usage = response.get("usage") if isinstance(response, dict) else None
        if not isinstance(usage, dict) or type(usage.get("completion_tokens")) is not int:
            raise ValueError("Source completion usage is unknown")
        if usage["completion_tokens"] < 0:
            raise ValueError("Source completion usage is negative")
        ceiling = call.get("request", {}).get("max_tokens")
        if type(ceiling) is not int or usage["completion_tokens"] > ceiling:
            raise ValueError("Source completion exceeded its actual response ceiling")
        used += usage["completion_tokens"]
    if used > limit:
        raise ValueError("Actual source completion cap exceeded")
    return limit - used


def actions_plan(messages: list[dict[str, Any]]) -> CompactPlan:
    return CompactPlan(
        steps=[
            CompactAction(
                tool_name=call["function"]["name"],
                arguments=json.loads(call["function"]["arguments"]),
            )
            for message in messages
            for call in message.get("tool_calls", [])
        ]
    )


def replay_generated(
    messages: list[dict[str, Any]], functions: dict[str, Any], original_ledger: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    """Replay unchanged generated actions and thoughts; replace only observations by execution."""
    output = deepcopy(messages[:2])
    seconds = 0.0
    index = 0
    for message in messages[2:]:
        if message["role"] != "assistant":
            continue
        output.append(deepcopy(message))
        for call in message.get("tool_calls", []):
            function = call["function"]
            original = original_ledger[index]
            arguments = json.loads(function["arguments"])
            if original["tool"] != function["name"] or original["arguments"] != arguments:
                raise ValueError("Original generated action differs from execution")
            import time

            started = time.monotonic()
            result = functions[function["name"]](**arguments)
            seconds += time.monotonic() - started
            expected_error = (
                original["result"].get("error_type")
                if isinstance(original["result"], dict)
                and original["result"].get("status") == "error"
                else None
            )
            from gemma4_agent.trajectories.evidence_compression import command_failure_observed

            check_replay_tool_error(
                result, expected_error, expected_command_failure=command_failure_observed(original)
            )
            output.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": function["name"],
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
            index += 1
    if index != len(original_ledger):
        raise ValueError("Generated ledger has unaccounted actions")
    return output, seconds


def check_generation_lineage(
    directory: Path,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    policy: str,
    task: dict[str, Any],
    settings: NaturalSettings,
    *,
    config: CollectionConfig | None = None,
    prefix_policy: str | None = None,
    factual_policy: str | None = None,
    teaching_hint: TeachingHint | None = None,
    source_completion_limit: Literal[8192] | None = None,
) -> None:
    """Bind every original thought/action to a response to exactly its public prefix."""
    require_teaching_mode(settings, teaching_hint)
    if settings.completion_control != "ordinary":
        if config is None:
            raise ValueError("Budgeted lineage requires its registered model/configuration")
        require_completion_profile(config, settings, source_completion_limit)
    if source_completion_limit is not None and settings.response_candidates != 1:
        raise ValueError("Source completion lineage requires one actual response")
    if teaching_hint is not None:
        require_hint_task(teaching_hint, task)
    if messages[:2] != public_prefix(task, policy):
        raise ValueError("Public issue or policy differs from registered inputs")
    if settings.factual_response_selection and settings.response_candidates <= 1:
        raise ValueError("Factual selection cannot be enabled on single-generation lineage")
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = [json.loads(line) for line in stream]
    if settings.completion_control == "budgeted_blind_v1":
        from gemma4_agent.trajectories.budgeted_generation_audit import audit_budgeted_generation

        if config is None:
            raise ValueError("Budgeted lineage requires its registered configuration")
        audit_budgeted_generation(
            directory, messages, tools, policy, task, settings, config, complete=True
        )
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if settings.response_candidates > 1:
        if config is None or not prefix_policy:
            raise ValueError(
                "Selected generation audit requires registered model and critic inputs"
            )
        if settings.factual_response_selection and not factual_policy:
            raise ValueError("Factual selection audit requires the registered factual policy")
        from gemma4_agent.trajectories.selection import audit_response_selection

        ledger = list(map(json.loads, (directory / "tools.jsonl").read_text().splitlines()))
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
        accounted = []
        names = {tool["function"]["name"] for tool in tools}
        for index in assistant_indices:
            prefix = messages[:index]
            final = not messages[index].get("tool_calls")
            seconds = sum(
                row["wall_s"] for row in ledger[: sum(m["role"] == "tool" for m in prefix)]
            )
            previous_ids = {c["id"] for m in prefix for c in m.get("tool_calls", [])}

            def normalize(raw: dict[str, Any], *, final: bool = final) -> dict[str, Any]:
                return normalize_response(
                    raw,
                    names,
                    final=final,
                    minimum_reasoning=settings.minimum_reasoning_characters,
                )

            def validate(
                candidate: dict[str, Any],
                *,
                prefix: list[dict[str, Any]] = prefix,
                seconds: float = seconds,
                previous_ids: set[str] = previous_ids,
            ) -> None:
                check_observation_claims(prefix, candidate)
                if settings.protect_documented_options:
                    from gemma4_agent.trajectories.retention import check_table_retention

                    check_table_retention(task["problem_statement"], candidate)
                check_pending_budget(tokenizer, prefix, candidate, tools, config, seconds)
                if any(c["id"] in previous_ids for c in candidate.get("tool_calls", [])):
                    raise ValueError("Model reused a tool identifier")

            accounted.extend(
                audit_response_selection(
                    config,
                    directory / "response-selection" / f"message-{index}",
                    public_generation_request(config, settings, prefix, tools, final=final),
                    calls,
                    messages[index],
                    attempts=settings.response_candidates,
                    message_index=index,
                    normalize=normalize,
                    validate=validate,
                    review_request=lambda candidate, prefix=prefix: review_request(
                        task["problem_statement"],
                        [*prefix, candidate],
                        prefix_policy,
                        prefix_index=len(prefix),
                        actor_tools=tools
                        if settings.public_review_context == "actor_tools_v1"
                        else None,
                    ),
                    factual_prefix=prefix if settings.factual_response_selection else None,
                    factual_issue=task["problem_statement"],
                    factual_policy=factual_policy or "",
                    independent_evidence_brief=settings.independent_evidence_brief,
                    independent_prefix_scope=settings.independent_prefix_scope,
                    independent_assertion_review=settings.independent_assertion_review,
                )
            )
        if accounted != list(range(len(calls))):
            raise ValueError("Generation selection omitted, reordered or duplicated provider calls")
        return
    if len(calls) != len(assistant_indices):
        raise ValueError("Generated assistant/provider count differs")
    names = {tool["function"]["name"] for tool in tools}
    for ordinal, (index, call) in enumerate(zip(assistant_indices, calls, strict=True)):
        if source_completion_limit is not None and settings.completion_control == "ordinary":
            remaining = remaining_source_completion(calls[:ordinal], source_completion_limit)
            if call["request"].get("max_tokens") != min(settings.response_tokens, remaining):
                raise ValueError("Actual source response ceiling differs from its remaining budget")
            remaining_source_completion(calls[: ordinal + 1], source_completion_limit)
        final = not messages[index].get("tool_calls")
        if call["request"]["messages"] != teacher_generation_messages(
            messages[:index], teaching_hint
        ):
            raise ValueError("Solver request contains non-public or future context")
        if config is not None:
            require_teacher_options(
                config,
                call["request"],
                public_reasoning_effort(settings, messages[:index], final=final),
            )
            expected, phase = source_generation_request(
                config,
                settings,
                messages[:index],
                tools,
                calls[:ordinal],
                final=final,
                teaching_hint=teaching_hint,
                source_completion_limit=source_completion_limit,
            )
            if call["request"] != expected:
                raise ValueError(
                    "Actual public generation request differs from its registered profile"
                )
        elif settings.reasoning_allocation == "observation_adaptive" and (
            call["request"].get("chat_template_kwargs", {}).get("reasoning_effort")
            != public_reasoning_effort(settings, messages[:index], final=final)
        ):
            raise ValueError("Actual adaptive thinking allocation differs from its public prefix")
        if not final and call["request"].get("tools") != tools:
            raise ValueError("Public tool declarations changed")
        actual = normalize_response(
            call["response"],
            names,
            final=final,
            minimum_reasoning=settings.minimum_reasoning_characters,
        )
        if actual != messages[index]:
            raise ValueError("Exported reasoning/action differs from actual generated bytes")
        if config is not None and phase is not None:
            require_phase_response(phase, actual)
            if source_completion_limit is not None:
                remaining_source_completion(calls[: ordinal + 1], source_completion_limit)
        check_observation_claims(messages[:index], actual)
        if settings.protect_documented_options:
            from gemma4_agent.trajectories.retention import check_table_retention

            check_table_retention(task["problem_statement"], actual)


def require_teaching_mode(settings: NaturalSettings, hint: TeachingHint | None) -> None:
    """Prevent an undeclared private hint or a silently unassisted guided run."""
    if settings.teaching_mode != hint_mode(hint):
        raise ValueError("Registered teaching mode and private hint disagree")


def public_generation_request(
    config: CollectionConfig,
    settings: NaturalSettings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    final: bool,
    teaching_hint: TeachingHint | None = None,
) -> dict[str, Any]:
    """Freeze the solver request independently of rejected responses and critic observations."""
    require_teaching_mode(settings, teaching_hint)
    request: dict[str, Any] = {
        "model": config.model,
        "messages": teacher_generation_messages(messages, teaching_hint),
        "temperature": settings.actor_temperature,
        "max_tokens": settings.response_tokens,
        "stream": False,
        **teacher_options(config, public_reasoning_effort(settings, messages, final=final)),
    }
    if settings.actor_top_p is not None:
        request["top_p"] = settings.actor_top_p
    if not final:
        request.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
    elif config.teacher_protocol != "glm_vllm":
        # DeepSeek's API keeps prior native thinking when tools are declared.
        # Disallow any new action while preserving that reasoning context.
        request.update(tools=tools, tool_choice="none", parallel_tool_calls=False)
    return request


def require_completion_profile(
    config: CollectionConfig, settings: NaturalSettings, limit: Literal[8192] | None
) -> None:
    if settings.completion_control != "ordinary":
        NaturalSettings.model_validate(settings.model_dump())
    if settings.completion_control != "ordinary" and (
        limit != 8192
        or config.teacher_protocol != "deepseek_vllm"
        or config.student.turns != 60
        or config.student.tool_calls != 60
        or config.student.generated_tokens != 8192
        or config.student.context_tokens != 32768
        or config.student.sequence_tokens != 32768
        or config.student.command_seconds != 60
        or config.student.virtual_l4_seconds != 360
        or settings.minimum_trajectory_reasoning_tokens < 64
    ):
        raise ValueError(
            "Budgeted blind completion requires local DeepSeek and original8192/60 caps"
        )


def source_generation_request(
    config: CollectionConfig,
    settings: NaturalSettings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    *,
    final: bool,
    teaching_hint: TeachingHint | None = None,
    source_completion_limit: Literal[8192] | None = None,
) -> tuple[dict[str, Any], CompletionPhase | None]:
    """Reconstruct original public inputs and the explicit completion-control wire."""
    require_completion_profile(config, settings, source_completion_limit)
    request = public_generation_request(
        config, settings, messages, tools, final=final, teaching_hint=teaching_hint
    )
    phase = None
    if source_completion_limit is not None:
        remaining = remaining_source_completion(calls, source_completion_limit)
        if not remaining:
            raise ValueError("Source completion budget exhausted before final answer")
        request["max_tokens"] = min(settings.response_tokens, remaining)
        if settings.completion_control == "budgeted_blind_v1":
            phase = completion_phase(
                messages, remaining, settings.response_tokens, config.student.turns
            )
            if final != (phase.name == "final"):
                raise ValueError("Actual submission state differs from bound public SDK history")
            request["max_tokens"] = phase.max_tokens
            if phase.name == "submit":
                if "submit_patch" not in {t["function"]["name"] for t in tools}:
                    raise ValueError("Original tool declarations lack submit_patch")
                request["tool_choice"] = {"type": "function", "function": {"name": "submit_patch"}}
    return request, phase


def review_request(
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    *,
    prefix_index: int | None = None,
    actor_tools: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    from gemma4_agent.trajectories.prefix_facts import prefix_order_review_checks

    if prefix_index is None:
        payload = {
            "original_issue": issue,
            "numbered_issue_lines": [
                {"line": index, "text": line}
                for index, line in enumerate(issue.splitlines(), start=1)
            ],
            "actual_messages": [
                {"message_index": index, **row} for index, row in enumerate(messages)
            ],
            "output_schema": NaturalTraceVerdict.model_json_schema(),
        }
    else:
        from gemma4_agent.trajectories.evidence_compression import PrefixVerdict

        payload = {
            "original_issue": issue,
            "prior_actual_messages": [
                {"message_index": index, **row} for index, row in enumerate(messages[:prefix_index])
            ],
            "pending_generated_message": {"message_index": prefix_index, **messages[prefix_index]},
            "output_schema": PrefixVerdict.model_json_schema(),
            "pending_results_and_future_messages": "UNAVAILABLE",
            "pending_literal_edit_effects": literal_edit_effects(messages[prefix_index]),
        }
    checks = prefix_order_review_checks(
        messages if prefix_index is None else messages[: prefix_index + 1],
        message_index=prefix_index,
    )
    if checks:
        payload["bounded_prefix_order_checks"] = checks
    if actor_tools is not None:
        from gemma4_agent.trajectories.public_review_context import public_tool_contract

        payload["actor_public_tool_contract"] = public_tool_contract(actor_tools)
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def literal_edit_effects(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Highlight literal changes in proposed edits, without inferring global removals or intent."""

    def identifiers(text: str) -> set[str]:
        found = set(re.findall(r"`([A-Za-z_]\w*)`", text))
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type != tokenize.STRING:
                    continue
                try:
                    value = ast.literal_eval(token.string)
                except (ValueError, SyntaxError):
                    continue
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z_]\w*", value):
                    found.add(value)
        except (tokenize.TokenError, IndentationError):
            pass
        return found

    effects = []
    for call in message.get("tool_calls", []):
        function = call["function"]
        if function["name"] != "edit_file":
            continue
        args = function["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args.get("old_string"), str) or not isinstance(
            args.get("new_string"), str
        ):
            continue
        old = identifiers(args["old_string"])
        new = identifiers(args["new_string"])
        effects.append(
            {
                "tool_call_id": call["id"],
                "filepath": args.get("filepath"),
                "literal_identifiers_removed_from_fragment": sorted(old - new),
                "literal_identifiers_added_to_fragment": sorted(new - old),
                "scope": "Literal replacement-fragment differences only; not global deletion or a verdict.",
            }
        )
    return effects


def require_natural_acceptance(
    verdict: NaturalTraceVerdict, issue: str, messages: list[dict[str, Any]]
) -> None:
    if (
        verdict.decision != "accept"
        or verdict.problems
        or not all(
            [
                verdict.reasoning_matches_actions,
                verdict.reasoning_is_substantive,
                verdict.observed_claims_supported,
                verdict.checks_meaningful,
                verdict.checks_not_weakened_to_match_implementation,
                verdict.no_solution_extraction,
            ]
        )
    ):
        raise ValueError("Public trajectory quality rejected: " + "; ".join(verdict.problems))
    for obligation in verdict.obligations:
        if not 1 <= obligation.issue_start_line <= obligation.issue_end_line <= len(
            issue.splitlines()
        ) or obligation.status not in {"fulfilled", "explicitly_optional"}:
            raise ValueError("Issue obligation is invented, missing or unverified")
        if obligation.status == "fulfilled" and not obligation.evidence_message_indices:
            raise ValueError("Fulfilled obligation has no actual evidence")
        if any(i < 2 or i >= len(messages) for i in obligation.evidence_message_indices):
            raise ValueError("Obligation evidence index is outside actual messages")
        if any(messages[i]["role"] != "tool" for i in obligation.evidence_message_indices):
            raise ValueError("Obligation evidence must be an actual tool observation")


async def review_natural(
    config: CollectionConfig,
    task: dict[str, Any],
    messages: list[dict[str, Any]],
    directory: Path,
    prefix_policy: str,
    quality_policy: str,
    *,
    evidence_brief: bool = False,
    prefix_scope: bool = False,
    actor_tools: list[dict[str, Any]] | None = None,
) -> None:
    from gemma4_agent.trajectories.evidence_compression import (
        PrefixVerdict,
        require_prefix_acceptance,
    )
    from gemma4_agent.trajectories.factual_stage import call_grounded_stage

    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        check_observation_claims(messages[:index], message)
        request = review_request(
            task["problem_statement"],
            messages,
            prefix_policy,
            prefix_index=index,
            actor_tools=actor_tools,
        )
        text, _ = await call_grounded_stage(
            config,
            request,
            messages,
            directory / f"prefix-{index}",
            message_index=index,
            evidence_brief=evidence_brief,
            prefix_scope=prefix_scope,
        )
        require_prefix_acceptance(parse_stage_record(PrefixVerdict, text))
    for repeat in range(2):
        text, _ = await call_grounded_stage(
            config,
            review_request(
                task["problem_statement"], messages, quality_policy, actor_tools=actor_tools
            ),
            messages,
            directory / f"complete-{repeat}",
            message_index=len(messages) - 1,
            evidence_brief=evidence_brief,
        )
        require_natural_acceptance(
            parse_stage_record(NaturalTraceVerdict, text), task["problem_statement"], messages
        )


def require_terminal_path(messages: list[dict[str, Any]]) -> None:
    """Require one submission followed by a genuine assistant final answer."""
    if (
        not messages
        or messages[-1]["role"] != "assistant"
        or messages[-1].get("tool_calls")
        or not messages[-1].get("content", "").strip()
    ):
        raise ValueError("Natural trajectory has no terminal assistant answer")
    calls = [
        call
        for message in messages
        if message["role"] == "assistant"
        for call in message.get("tool_calls", [])
    ]
    submissions = [call for call in calls if call["function"]["name"] == "submit_patch"]
    if len(submissions) != 1 or submissions[0] != calls[-1]:
        raise ValueError("Natural trajectory must submit once with no subsequent tool action")
    if (
        len(messages) < 3
        or messages[-2]["role"] != "tool"
        or (messages[-2].get("tool_call_id") != submissions[0]["id"])
    ):
        raise ValueError("Final answer has no actual submission observation")


def require_terminal_targets(record: dict[str, Any], stop_token_id: int) -> None:
    """Reject export that drops the final completion or its closing token from loss."""
    require_terminal_path(record["messages"])
    encoding = record["encoding"]
    positions = [i for i, value in enumerate(encoding["input_ids"]) if value == stop_token_id]
    if not positions or any(
        encoding["labels"][i] != encoding["input_ids"][i] or encoding["loss_mask"][i] != 1
        for i in range(positions[-1], len(encoding["input_ids"]))
    ):
        raise ValueError("Natural terminal completion has no supervised closing token")


def encode_natural(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    config: CollectionConfig,
    seconds: float,
) -> dict[str, Any]:
    from gemma4_agent.trajectories.quality import (
        encoding_errors,
        observation_mask_errors,
        reasoning_mask_errors,
    )

    require_terminal_path(messages)
    messages, transformations = natural_student_messages(messages)
    budget = check_limits(tokenizer, messages, tools, config.student, seconds)
    if not budget["passed"]:
        raise ValueError("Natural replay exceeds student limits: " + "; ".join(budget["errors"]))
    record = {
        "messages": messages,
        "tools": tools,
        "budget": budget,
        "encoding": training_encoding(tokenizer, messages, tools),
        "reasoning_targets": True,
        "annotation_policy": "actual_online_text_transcoded_to_gemma_channels",
        "normalization": transformations,
    }
    stop_token_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if not isinstance(stop_token_id, int) or stop_token_id == tokenizer.unk_token_id:
        raise ValueError("Pinned Gemma tokenizer has no actual turn-stop token")
    require_terminal_targets(record, stop_token_id)
    errors = (
        encoding_errors(record)
        + observation_mask_errors(record, tokenizer)
        + reasoning_mask_errors(record, tokenizer, require_each_action=False)
    )
    if errors:
        raise ValueError("Natural target mask audit failed: " + "; ".join(errors))
    return record
