import asyncio
import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.agent import context, instrument_tools
from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.budgets import check_limits, gemma_messages, tokens
from gemma4_agent.trajectories.contracts import CollectionConfig, write_json
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_observation_claims,
    check_pending_budget,
    check_trajectory_reasoning,
    natural_student_messages,
    public_tool_declarations,
)
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.sandbox import NativeSandbox
from gemma4_agent.trajectories.teaching_handoff import (
    HandoffLedger,
    HandoffSourceMethod,
    audit_handoff_requests,
    handoff_request,
    handoff_view,
    new_handoff,
    record_handoff_response,
    record_handoff_result,
)
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


def require_handoff_budgets(config: CollectionConfig) -> None:
    """Keep the proposed method on its exact original student limits."""
    expected = {
        "context_tokens": 32768,
        "sequence_tokens": 32768,
        "generated_tokens": 8192,
        "tool_calls": 60,
        "turns": 60,
        "command_seconds": 60,
        "virtual_l4_seconds": 360,
    }
    if any(getattr(config.student, key) != value for key, value in expected.items()):
        raise ValueError("Handoff requires the registered32768/8192/60/360 student limits")


def check_handoff_request_room(
    config: CollectionConfig,
    ledger: HandoffLedger,
    request: dict[str, Any],
    tokenizer: Any,
    teacher_tokenizer: Any,
    tool_seconds: float,
) -> None:
    """Refuse an oversized actual request without truncating observations or inferring handoff."""
    view = handoff_view(ledger)
    projected, _ = natural_student_messages(view.messages)
    measured = check_limits(tokenizer, projected, ledger.public_tools, config.student, tool_seconds)
    if not measured["passed"]:
        raise ValueError("Handoff student prefix exceeds budget: " + "; ".join(measured["errors"]))
    # Reserve real public generation room in both the context and retained target.
    if view.phase == "builder" and (
        tokens(tokenizer, projected, ledger.public_tools, prompt=True) + 2048 > 32768
        or measured["generated_tokens"] + 2048 > 8192
    ):
        raise ValueError("Handoff public continuation reserve does not fit the student prefix")
    # The OpenAI server parses valid JSON-object arguments before rendering GLM's
    # mapping-based template. Count a deep copy; retain the original HTTP request.
    teacher_messages = gemma_messages(request["messages"])
    if any(
        not isinstance(call["function"]["arguments"], dict)
        for message in teacher_messages
        for call in message.get("tool_calls", [])
    ):
        raise ValueError("GLM counting requires complete object tool arguments")
    encoded = teacher_tokenizer.apply_chat_template(
        teacher_messages,
        tools=request.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=request["chat_template_kwargs"]["reasoning_effort"],
    )
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if len(encoded) + request["max_tokens"] > config.teacher_context_tokens:
        raise ValueError("Handoff actual teacher request exceeds the complete context cap")


async def handoff_rollout(
    config: CollectionConfig,
    settings: NaturalSettings,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    policy: str,
    builder_policy: str,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    teaching_hint: ReferenceSolutionHint,
    method: HandoffSourceMethod = "online_handoff_v1",
) -> dict[str, Any]:
    """Construct and continue in one SDK context; no final reasoning is reconstructed."""
    require_handoff_budgets(config)
    if settings.minimum_trajectory_reasoning_tokens < 64:
        raise ValueError("Handoff requires at least64 genuine public thinking tokens")
    directory.mkdir(parents=True, exist_ok=False)
    execution = config.model_copy(
        update={
            "teacher_seconds": settings.attempt_seconds,
            "teacher_tool_calls": 60,
            "teacher_turns": 60,
            "teacher_command_seconds": 60,
        }
    )
    public_task = {
        key: task[key] for key in ["instance_id", "repo", "base_commit", "problem_statement"]
    }
    ctx = context(execution, sandbox, container, public_task, directory, teacher=True)
    try:
        functions = instrument_tools(
            ctx,
            directory,
            guarded_file_tools=True,
            guarded_source_edits=True,
            guarded_arguments=True,
        )
        tools = public_tool_declarations(functions)
        ledger = new_handoff(
            public_task, policy, tools, teaching_hint, builder_policy, method=method
        )
        if {tool["function"]["name"] for tool in tools} != set(functions):
            raise ValueError("Handoff declarations differ from the actual SDK executor")
        write_json(directory / "declared-tools.json", tools)
    except Exception:
        ctx.stop_agent_session()
        raise
    capture = ProviderCapture(directory)
    seconds = 0.0
    error = None
    try:
        async with capture.client() as client, asyncio.timeout(settings.attempt_seconds):
            while not handoff_view(ledger).finished:
                before = handoff_view(ledger)
                request = handoff_request(config, settings, ledger)
                check_handoff_request_room(
                    config, ledger, request, tokenizer, teacher_tokenizer, seconds
                )
                response = await client.post(config.endpoint + "/chat/completions", json=request)
                response.raise_for_status()
                if not capture.summary()["usage_complete"]:
                    raise ValueError("Handoff source has incomplete provider usage")
                pending = record_handoff_response(
                    config, settings, ledger, request, response.json()
                )
                event = pending.events[-1]
                check_observation_claims(
                    before.private_builder_messages
                    if before.phase == "builder"
                    else before.messages,
                    event.message,
                )
                if settings.protect_documented_options:
                    from gemma4_agent.trajectories.retention import check_table_retention

                    check_table_retention(public_task["problem_statement"], event.message)
                after = handoff_view(pending)
                if event.kind != "handoff":
                    check_pending_budget(
                        tokenizer, before.messages, after.messages[-1], tools, config, seconds
                    )
                ledger = pending
                write_json(directory / "private-handoff-ledger.json", ledger.model_dump())
                write_json(directory / "messages.json", after.messages)
                if event.kind in {"handoff", "final"}:
                    continue
                call = after.pending_call
                if call is None or call["function"]["name"] not in {
                    tool["function"]["name"] for tool in request.get("tools", [])
                }:
                    raise ValueError("Handoff dispatch lacks an allowed phase-bound SDK call")
                function = call["function"]
                result = await asyncio.to_thread(
                    functions[function["name"]], **json.loads(function["arguments"])
                )
                actual_tools = [
                    json.loads(line)
                    for line in (directory / "tools.jsonl").read_text().splitlines()
                ]
                seconds = sum(row["wall_s"] for row in actual_tools)
                ledger = record_handoff_result(
                    ledger,
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": function["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    },
                )
                if function["name"] == "submit_patch" and not ctx.patch_submitted:
                    raise ValueError("Handoff public submission did not actually complete")
                write_json(directory / "private-handoff-ledger.json", ledger.model_dump())
                write_json(directory / "messages.json", handoff_view(ledger).messages)
            if not ctx.patch_submitted or not ctx.submitted_patch:
                raise ValueError("Handoff source has no actual submitted production patch")
            check_trajectory_reasoning(tokenizer, handoff_view(ledger).messages, settings)
            audit_handoff_requests(config, settings, ledger)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.stop_agent_session()
        write_json(directory / "private-handoff-ledger.json", ledger.model_dump())
        write_json(directory / "messages.json", handoff_view(ledger).messages)
        (directory / "patch.diff").write_text(ctx.submitted_patch or "")
        raw = sandbox.exec(container, "git add -N . && git diff --binary _swegemma_baseline")
        (directory / "workspace.diff").write_text(raw.stdout)
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        try:
            if raw.exit_code:
                raise ValueError("Unfiltered handoff workspace diff is unavailable")
            check_workspace_writes(raw.stdout)
        except ValueError as exc:
            error = error or str(exc)
        summary = {
            "submitted": bool(ctx.patch_submitted),
            "error": error,
            "provider": capture.summary(),
            "tool_wall_s": seconds,
            "method": ledger.schema_version,
            "complete_handoff": handoff_view(ledger).finished,
            "training_qualified": False,
            "accepted": False,
        }
        write_json(directory / "solve.json", summary)
    return summary


def audit_handoff_generation(
    config: CollectionConfig,
    settings: NaturalSettings,
    task: dict[str, Any],
    policy: str,
    builder_policy: str,
    hint: ReferenceSolutionHint,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    method: HandoffSourceMethod = "online_handoff_v1",
) -> dict[str, Any]:
    """Bind complete phase data to captured provider and SDK journals without new execution."""
    require_handoff_budgets(config)
    ledger = HandoffLedger.model_validate_json(
        (directory / "private-handoff-ledger.json").read_bytes()
    )
    tools = json.loads((directory / "declared-tools.json").read_bytes())
    expected = new_handoff(task, policy, tools, hint, builder_policy, method=method)
    if ledger.model_copy(update={"events": []}) != expected:
        raise ValueError("Handoff task, public policy, private guidance or tools changed")
    summary = json.loads((directory / "solve.json").read_bytes())
    if summary["error"] or not summary["submitted"] or not summary["complete_handoff"]:
        raise ValueError("Handoff source is incomplete or failed")
    check_provider_lineage(directory, summary["provider"])
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = list(map(json.loads, stream))
    generated = [event for event in ledger.events if event.kind != "result"]
    if len(calls) != len(generated):
        raise ValueError("Handoff provider calls were omitted or invented")
    for event, call in zip(generated, calls, strict=True):
        if event.request != call["request"] or event.response != call["response"]:
            raise ValueError("Handoff event differs from its captured provider request/response")
    sdk = [json.loads(line) for line in (directory / "tools.jsonl").read_text().splitlines()]
    results = [event for event in ledger.events if event.kind == "result"]
    if len(sdk) != len(results):
        raise ValueError("Handoff exported SDK coverage differs from actual execution")
    before = expected
    used = 0.0
    action_index = 0
    for event in ledger.events:
        if event.kind == "result":
            actual = sdk[action_index]
            pending_call = handoff_view(before).pending_call
            if pending_call is None:
                raise ValueError("Handoff SDK observation has no action")
            function = pending_call["function"]
            if (
                actual["tool"] != function["name"]
                or actual.get("positional") not in [[], ()]
                or actual["arguments"] != json.loads(function["arguments"])
                or event.message["content"] != json.dumps(actual["result"], ensure_ascii=False)
            ):
                raise ValueError("Handoff actual SDK action/result differs from retained execution")
            used += actual["wall_s"]
            action_index += 1
            before = record_handoff_result(before, event.message)
        else:
            request = handoff_request(config, settings, before)
            check_handoff_request_room(config, before, request, tokenizer, teacher_tokenizer, used)
            if event.request is None or event.response is None:
                raise ValueError("Handoff model event lacks original data")
            prior = handoff_view(before)
            after = record_handoff_response(config, settings, before, event.request, event.response)
            check_observation_claims(
                prior.private_builder_messages if prior.phase == "builder" else prior.messages,
                event.message,
            )
            if settings.protect_documented_options:
                from gemma4_agent.trajectories.retention import check_table_retention

                check_table_retention(task["problem_statement"], event.message)
            if event.kind != "handoff":
                check_pending_budget(
                    tokenizer, prior.messages, handoff_view(after).messages[-1], tools, config, used
                )
            before = after
    view = handoff_view(before)
    if (
        view.messages != json.loads((directory / "messages.json").read_bytes())
        or used != summary["tool_wall_s"]
    ):
        raise ValueError("Handoff exported projection or actual tool time changed")
    check_trajectory_reasoning(tokenizer, view.messages, settings)
    return audit_handoff_requests(config, settings, ledger)
