import asyncio
import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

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
from gemma4_agent.trajectories.public_curation import (
    PublicCurationLedger,
    audit_curation_requests,
    curation_request,
    curation_view,
    new_public_curation,
    record_curation_response,
    record_curation_result,
)
from gemma4_agent.trajectories.sandbox import NativeSandbox
from gemma4_agent.trajectories.teaching_handoff_rollout import require_handoff_budgets
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


def check_curation_request_room(
    config: CollectionConfig,
    ledger: PublicCurationLedger,
    request: dict[str, Any],
    tokenizer: Any,
    teacher_tokenizer: Any,
    seconds: float,
) -> None:
    """Count complete student prefixes and actual GLM requests without changing either."""
    view = curation_view(ledger)
    student, _ = natural_student_messages(view.messages)
    measured = check_limits(tokenizer, student, ledger.public_tools, config.student, seconds)
    if not measured["passed"]:
        raise ValueError("Curation student prefix exceeds budget: " + "; ".join(measured["errors"]))
    actual = gemma_messages(request["messages"])
    if any(
        not isinstance(call["function"]["arguments"], dict)
        for message in actual
        for call in message.get("tool_calls", [])
    ):
        raise ValueError("GLM counting requires complete object tool arguments")
    encoded = teacher_tokenizer.apply_chat_template(
        actual,
        tools=request.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=request["chat_template_kwargs"]["reasoning_effort"],
    )
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if len(encoded) + request["max_tokens"] > config.teacher_context_tokens:
        raise ValueError("Curation actual teacher request exceeds its complete context cap")


def check_selected_curation_action(
    config: CollectionConfig,
    settings: NaturalSettings,
    ledger: PublicCurationLedger,
    tokenizer: Any,
    seconds: float,
) -> None:
    view = curation_view(ledger)
    if view.phase not in {"result", "finished"}:
        raise ValueError("No selected original curation response to validate")
    message = view.messages[-1]
    check_observation_claims(view.messages[:-1], message)
    if settings.protect_documented_options:
        from gemma4_agent.trajectories.retention import check_table_retention

        check_table_retention(ledger.original_issue, message)
    check_pending_budget(
        tokenizer, view.messages[:-1], message, ledger.public_tools, config, seconds
    )


async def public_curation_rollout(
    config: CollectionConfig,
    settings: NaturalSettings,
    sandbox: NativeSandbox,
    container: str,
    task: dict[str, Any],
    policy: str,
    selector_policy: str,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
    *,
    teaching_hint: ReferenceSolutionHint,
) -> dict[str, Any]:
    """Generate blind public pairs, select privately, then execute one unchanged SDK action."""
    require_handoff_budgets(config)
    if settings.minimum_trajectory_reasoning_tokens < 64:
        raise ValueError("Curation requires at least64 genuine native reasoning tokens")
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
        if {tool["function"]["name"] for tool in tools} != set(functions):
            raise ValueError("Curation declarations differ from the actual SDK executor")
        ledger = new_public_curation(public_task, policy, tools, teaching_hint, selector_policy)
        curation_request(config, settings, ledger)
        write_json(directory / "declared-tools.json", tools)
    except Exception:
        ctx.stop_agent_session()
        raise
    capture = ProviderCapture(directory)
    seconds = 0.0
    error = None
    try:
        async with capture.client() as client, asyncio.timeout(settings.attempt_seconds):
            while curation_view(ledger).phase != "finished":
                before = curation_view(ledger)
                if before.phase == "rejected":
                    raise ValueError("Private curator rejected both candidates; no fallback")
                request = curation_request(config, settings, ledger)
                check_curation_request_room(
                    config, ledger, request, tokenizer, teacher_tokenizer, seconds
                )
                async with asyncio.timeout(120 if before.phase == "selection" else 1900):
                    response = await client.post(
                        config.endpoint.rstrip("/") + "/chat/completions", json=request
                    )
                response.raise_for_status()
                if not capture.summary()["usage_complete"]:
                    raise ValueError("Curation source has incomplete provider usage")
                ledger = record_curation_response(
                    config, settings, ledger, request, response.json()
                )
                write_json(directory / "private-curation-ledger.json", ledger.model_dump())
                view = curation_view(ledger)
                write_json(directory / "messages.json", view.messages)
                if view.phase not in {"result", "finished"}:
                    continue
                check_selected_curation_action(config, settings, ledger, tokenizer, seconds)
                if view.phase == "finished":
                    continue
                call = view.pending_call
                if call is None:
                    raise ValueError("Curation dispatch lacks its selected original action")
                function = call["function"]
                result = await asyncio.to_thread(
                    functions[function["name"]], **json.loads(function["arguments"])
                )
                sdk = [
                    json.loads(line)
                    for line in (directory / "tools.jsonl").read_text().splitlines()
                ]
                seconds = sum(row["wall_s"] for row in sdk)
                ledger = record_curation_result(
                    ledger,
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": function["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    },
                )
                if function["name"] == "submit_patch" and not ctx.patch_submitted:
                    raise ValueError("Selected curation submit did not actually complete")
                write_json(directory / "private-curation-ledger.json", ledger.model_dump())
                write_json(directory / "messages.json", curation_view(ledger).messages)
            if not ctx.patch_submitted or not ctx.submitted_patch:
                raise ValueError("Curation source has no actual submitted production patch")
            check_trajectory_reasoning(tokenizer, curation_view(ledger).messages, settings)
            audit_curation_requests(config, settings, ledger)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ctx.stop_agent_session()
        write_json(directory / "private-curation-ledger.json", ledger.model_dump())
        write_json(directory / "messages.json", curation_view(ledger).messages)
        (directory / "patch.diff").write_text(ctx.submitted_patch or "")
        raw = sandbox.exec(container, "git add -N . && git diff --binary _swegemma_baseline")
        (directory / "workspace.diff").write_text(raw.stdout)
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        try:
            if raw.exit_code:
                raise ValueError("Unfiltered curation workspace diff is unavailable")
            check_workspace_writes(raw.stdout)
        except ValueError as exc:
            error = error or str(exc)
        summary = {
            "submitted": bool(ctx.patch_submitted),
            "error": error,
            "provider": capture.summary(),
            "tool_wall_s": seconds,
            "method": ledger.schema_version,
            "complete_curation": curation_view(ledger).phase == "finished",
            "accepted": False,
            "training_qualified": False,
        }
        write_json(directory / "solve.json", summary)
    return summary


def audit_public_curation_generation(
    config: CollectionConfig,
    settings: NaturalSettings,
    task: dict[str, Any],
    policy: str,
    selector_policy: str,
    hint: ReferenceSolutionHint,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
) -> dict[str, Any]:
    """Bind complete causal selection data to captured provider rows and actual SDK actions."""
    require_handoff_budgets(config)
    tools = json.loads((directory / "declared-tools.json").read_bytes())
    ledger = PublicCurationLedger.model_validate_json(
        (directory / "private-curation-ledger.json").read_bytes()
    )
    before = new_public_curation(task, policy, tools, hint, selector_policy)
    if ledger.model_copy(update={"events": []}) != before:
        raise ValueError("Curation task, reference, policy or original tools changed")
    summary = json.loads((directory / "solve.json").read_bytes())
    if summary["error"] or not summary["submitted"] or not summary["complete_curation"]:
        raise ValueError("Curation source is incomplete or failed")
    check_provider_lineage(directory, summary["provider"])
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = list(map(json.loads, stream))
    generated = [event for event in ledger.events if event.kind != "result"]
    if len(calls) != len(generated) or any(
        event.request != call["request"] or event.response != call["response"]
        for event, call in zip(generated, calls, strict=True)
    ):
        raise ValueError("Curation events differ from complete captured provider rows")
    sdk = [json.loads(line) for line in (directory / "tools.jsonl").read_text().splitlines()]
    results = [event for event in ledger.events if event.kind == "result"]
    if len(sdk) != len(results):
        raise ValueError("Curation SDK journal coverage differs from selected execution")
    seconds = 0.0
    sdk_index = 0
    for event in ledger.events:
        if event.kind == "result":
            actual = sdk[sdk_index]
            call = curation_view(before).pending_call
            if call is None or event.observation is None:
                raise ValueError("Curation observation lacks its selected original action")
            if (
                actual["tool"] != call["function"]["name"]
                or actual.get("positional") not in [[], ()]
                or actual["arguments"] != json.loads(call["function"]["arguments"])
                or event.observation["content"] != json.dumps(actual["result"], ensure_ascii=False)
            ):
                raise ValueError("Curation SDK action or result changed after execution")
            seconds += actual["wall_s"]
            sdk_index += 1
            before = record_curation_result(before, event.observation)
        else:
            request = curation_request(config, settings, before)
            check_curation_request_room(
                config, before, request, tokenizer, teacher_tokenizer, seconds
            )
            if event.request is None or event.response is None:
                raise ValueError("Curation provider event lacks original data")
            before = record_curation_response(
                config, settings, before, event.request, event.response
            )
            if curation_view(before).phase in {"result", "finished"}:
                check_selected_curation_action(config, settings, before, tokenizer, seconds)
    view = curation_view(before)
    if view.phase != "finished" or (
        view.messages != json.loads((directory / "messages.json").read_bytes())
        or seconds != summary["tool_wall_s"]
        or (directory / "patch.diff").read_text() == ""
    ):
        raise ValueError("Curation final projection, patch or actual tool time changed")
    check_trajectory_reasoning(tokenizer, view.messages, settings)
    return audit_curation_requests(config, settings, ledger)
