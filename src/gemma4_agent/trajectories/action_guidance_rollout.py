import asyncio
import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.action_guidance import (
    ActionBinding,
    ActionGuidanceLedger,
    audit_action_guidance,
    guidance_request,
    guidance_view,
    new_action_guidance,
    record_guidance_response,
    record_guidance_result,
)
from gemma4_agent.trajectories.agent import context, instrument_tools
from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.budgets import check_limits, gemma_messages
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
from gemma4_agent.trajectories.teaching_handoff_rollout import require_handoff_budgets
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


def check_guidance_request_room(
    config: CollectionConfig,
    ledger: ActionGuidanceLedger,
    request: dict[str, Any],
    tokenizer: Any,
    teacher_tokenizer: Any,
    seconds: float,
) -> None:
    """Count complete real contexts and the student projection without dropping observations."""
    view = guidance_view(ledger)
    projected, _ = natural_student_messages(view.messages)
    measured = check_limits(tokenizer, projected, ledger.public_tools, config.student, seconds)
    if not measured["passed"]:
        raise ValueError("Guidance student prefix exceeds budget: " + "; ".join(measured["errors"]))
    teacher_messages = gemma_messages(request["messages"])
    if any(
        not isinstance(c["function"]["arguments"], dict)
        for m in teacher_messages
        for c in m.get("tool_calls", [])
    ):
        raise ValueError("Guidance GLM counting requires complete object arguments")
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
        raise ValueError("Guidance actual teacher context exceeds the complete cap")


def check_actor_message(
    config: CollectionConfig,
    settings: NaturalSettings,
    task: dict[str, Any],
    before: ActionGuidanceLedger,
    after: ActionGuidanceLedger,
    tokenizer: Any,
    seconds: float,
) -> None:
    """Validate the actual actor against public observations, never against a private proposal."""
    prior = guidance_view(before)
    message = after.events[-1].message
    check_observation_claims(prior.messages, message)
    if settings.protect_documented_options:
        from gemma4_agent.trajectories.retention import check_table_retention

        check_table_retention(task["problem_statement"], message)
    check_pending_budget(tokenizer, prior.messages, message, before.public_tools, config, seconds)


async def action_guidance_rollout(
    config: CollectionConfig,
    settings: NaturalSettings,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    policy: str,
    guide_policy: str,
    actor_policy: str,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    teaching_hint: ReferenceSolutionHint,
    action_binding: ActionBinding = "advisory",
) -> dict[str, Any]:
    """Guide one actual actor from clean base; proposals never dispatch or create observations."""
    require_handoff_budgets(config)
    if settings.minimum_trajectory_reasoning_tokens < 64:
        raise ValueError("Prospective guidance requires64 genuine native actor thinking tokens")
    directory.mkdir(parents=True, exist_ok=False)
    execution = config.model_copy(
        update={
            "teacher_seconds": settings.attempt_seconds,
            "teacher_tool_calls": 60,
            "teacher_turns": 60,
            "teacher_command_seconds": 60,
        }
    )
    public_task = {k: task[k] for k in ["instance_id", "repo", "base_commit", "problem_statement"]}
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
        ledger = new_action_guidance(
            public_task,
            policy,
            tools,
            teaching_hint,
            guide_policy,
            actor_policy,
            action_binding=action_binding,
        )
        if {t["function"]["name"] for t in tools} != set(functions):
            raise ValueError("Guidance declarations differ from the actual SDK executor")
        write_json(directory / "declared-tools.json", tools)
    except Exception:
        ctx.stop_agent_session()
        raise
    capture = ProviderCapture(directory)
    seconds = 0.0
    error = None
    try:
        async with capture.client() as client, asyncio.timeout(settings.attempt_seconds):
            while guidance_view(ledger).phase != "finished":
                before = guidance_view(ledger)
                request = guidance_request(config, settings, ledger)
                check_guidance_request_room(
                    config, ledger, request, tokenizer, teacher_tokenizer, seconds
                )
                async with asyncio.timeout(
                    120 if before.phase == "guide" else settings.attempt_seconds
                ):
                    response = await client.post(
                        config.endpoint + "/chat/completions", json=request
                    )
                response.raise_for_status()
                if not capture.summary()["usage_complete"]:
                    raise ValueError("Guidance has incomplete actual provider usage")
                pending = record_guidance_response(
                    config, settings, ledger, request, response.json()
                )
                if before.phase == "actor":
                    check_actor_message(
                        config, settings, public_task, ledger, pending, tokenizer, seconds
                    )
                ledger = pending
                write_json(directory / "private-action-guidance-ledger.json", ledger.model_dump())
                write_json(directory / "messages.json", guidance_view(ledger).messages)
                if guidance_view(ledger).phase != "result":
                    continue
                call = guidance_view(ledger).pending_call
                if call is None or call["function"]["name"] not in functions:
                    raise ValueError("Guidance SDK dispatch has no actual actor call")
                function = call["function"]
                result = await asyncio.to_thread(
                    functions[function["name"]], **json.loads(function["arguments"])
                )
                actual_tools = list(
                    map(json.loads, (directory / "tools.jsonl").read_text().splitlines())
                )
                seconds = sum(row["wall_s"] for row in actual_tools)
                ledger = record_guidance_result(
                    ledger,
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": function["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    },
                )
                if function["name"] == "submit_patch" and not ctx.patch_submitted:
                    raise ValueError("Guided actor submission did not actually complete")
                write_json(directory / "private-action-guidance-ledger.json", ledger.model_dump())
                write_json(directory / "messages.json", guidance_view(ledger).messages)
            if not ctx.patch_submitted or not ctx.submitted_patch:
                raise ValueError("Guided actor has no actual submitted production patch")
            check_trajectory_reasoning(tokenizer, guidance_view(ledger).messages, settings)
            audit_action_guidance(config, settings, ledger)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.stop_agent_session()
        write_json(directory / "private-action-guidance-ledger.json", ledger.model_dump())
        write_json(directory / "messages.json", guidance_view(ledger).messages)
        (directory / "patch.diff").write_text(ctx.submitted_patch or "")
        raw = sandbox.exec(container, "git add -N . && git diff --binary _swegemma_baseline")
        (directory / "workspace.diff").write_text(raw.stdout)
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        try:
            if raw.exit_code:
                raise ValueError("Unfiltered guidance workspace diff is unavailable")
            check_workspace_writes(raw.stdout)
        except ValueError as exc:
            error = error or str(exc)
        summary = {
            "submitted": bool(ctx.patch_submitted),
            "error": error,
            "provider": capture.summary(),
            "tool_wall_s": seconds,
            "method": ledger.schema_version,
            "complete_guidance": guidance_view(ledger).phase == "finished",
            "accepted": False,
            "training_qualified": False,
        }
        write_json(directory / "solve.json", summary)
    return summary


def audit_guided_action_generation(
    config: CollectionConfig,
    settings: NaturalSettings,
    task: dict[str, Any],
    policy: str,
    guide_policy: str,
    actor_policy: str,
    hint: ReferenceSolutionHint,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    action_binding: ActionBinding = "advisory",
) -> dict[str, Any]:
    """Recompute guide/actor contexts and bind all original messages to provider and SDK journals."""
    require_handoff_budgets(config)
    ledger = ActionGuidanceLedger.model_validate_json(
        (directory / "private-action-guidance-ledger.json").read_bytes()
    )
    tools = json.loads((directory / "declared-tools.json").read_bytes())
    expected = new_action_guidance(
        task, policy, tools, hint, guide_policy, actor_policy, action_binding=action_binding
    )
    if ledger.model_copy(update={"events": []}) != expected:
        raise ValueError("Guidance task, hint, policies or tools changed")
    summary = json.loads((directory / "solve.json").read_bytes())
    if summary["error"] or not summary["submitted"] or not summary["complete_guidance"]:
        raise ValueError("Guidance source is incomplete or failed")
    check_provider_lineage(directory, summary["provider"])
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = list(map(json.loads, stream))
    events = [e for e in ledger.events if e.phase != "result"]
    if len(calls) != len(events):
        raise ValueError("Guidance provider calls were omitted or invented")
    response_ids = [c["response"].get("id") for c in calls]
    if any(not isinstance(x, str) or not x for x in response_ids) or len(set(response_ids)) != len(
        response_ids
    ):
        raise ValueError("Guidance requires unique nonempty actual provider response IDs")
    for event, call in zip(events, calls, strict=True):
        if event.request != call["request"] or event.response != call["response"]:
            raise ValueError("Guidance event differs from captured provider bytes")
    sdk = list(map(json.loads, (directory / "tools.jsonl").read_text().splitlines()))
    if len(sdk) != sum(e.phase == "result" for e in ledger.events):
        raise ValueError("Guidance actor SDK coverage differs from actual execution")
    before = expected
    seconds = 0.0
    action_index = 0
    for event in ledger.events:
        if event.phase == "result":
            actual = sdk[action_index]
            pending = guidance_view(before).pending_call
            if pending is None:
                raise ValueError("Guidance SDK observation lacks an actor action")
            if (
                actual["tool"] != pending["function"]["name"]
                or actual.get("positional") not in [[], ()]
                or actual["arguments"] != json.loads(pending["function"]["arguments"])
                or event.message["content"] != json.dumps(actual["result"], ensure_ascii=False)
            ):
                raise ValueError("Guidance SDK ledger differs from actual actor action/result")
            seconds += actual["wall_s"]
            action_index += 1
            before = record_guidance_result(before, event.message)
        else:
            request = guidance_request(config, settings, before)
            check_guidance_request_room(
                config, before, request, tokenizer, teacher_tokenizer, seconds
            )
            if event.request is None or event.response is None:
                raise ValueError("Guidance model event lacks original request/response")
            after = record_guidance_response(
                config, settings, before, event.request, event.response
            )
            if event.phase == "actor":
                check_actor_message(config, settings, task, before, after, tokenizer, seconds)
            before = after
    if (
        guidance_view(before).messages != json.loads((directory / "messages.json").read_bytes())
        or seconds != summary["tool_wall_s"]
    ):
        raise ValueError("Guidance public history or actual SDK time changed")
    check_trajectory_reasoning(tokenizer, guidance_view(before).messages, settings)
    return audit_action_guidance(config, settings, ledger)
