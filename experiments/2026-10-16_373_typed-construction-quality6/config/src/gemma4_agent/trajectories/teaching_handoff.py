import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ConfigDict, Field

from gemma4_agent.trajectories.agent import TOOLS
from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord, json_digest
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    normalize_response,
    public_generation_request,
    public_prefix,
)
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint, require_hint_task

type HandoffSourceMethod = Literal["online_handoff_v1", "online_handoff_v2"]
CONSTRUCTION_SDK_TOOLS = frozenset(
    {
        "read_file",
        "edit_file",
        "write_file",
        "get_status",
        "get_code_neighbors",
        "search_similar_code",
    }
)
PRIVATE_HANDOFF = {
    "type": "function",
    "function": {
        "name": "handoff_to_public",
        "description": "Finish private construction and transfer to public validation. No SDK execution.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
}


class HandoffEvent(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    phase: Literal["builder", "public"]
    kind: Literal["action", "result", "handoff", "final"]
    message: dict[str, Any]
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None


class HandoffLedger(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["online_teaching_handoff_v1", "online_teaching_handoff_v2"] = (
        "online_teaching_handoff_v1"
    )
    public_prefix: list[dict[str, Any]] = Field(min_length=2, max_length=2)
    public_tools: list[dict[str, Any]] = Field(min_length=2, max_length=len(TOOLS))
    private_hint: ReferenceSolutionHint
    builder_policy: str = Field(min_length=1)
    events: list[HandoffEvent] = Field(default_factory=list, max_length=120)


@dataclass(frozen=True)
class HandoffView:
    phase: Literal["builder", "public"]
    messages: list[dict[str, Any]]
    private_builder_messages: list[dict[str, Any]]
    pending_call: dict[str, Any] | None
    submitted: bool
    finished: bool
    turns: int
    tool_calls: int
    builder_tool_calls: int
    completion_tokens: int
    builder_completion_tokens: int
    public_model_message_indices: list[int]


def new_handoff(
    task: dict[str, Any],
    public_policy: str,
    tools: list[dict[str, Any]],
    hint: ReferenceSolutionHint,
    builder_policy: str,
    *,
    method: HandoffSourceMethod = "online_handoff_v1",
) -> HandoffLedger:
    """Start a private data ledger; no model, filesystem or SDK operation is performed."""
    require_hint_task(hint, task)
    if method not in {"online_handoff_v1", "online_handoff_v2"}:
        raise ValueError("Unknown closed handoff source method")
    ledger = HandoffLedger(
        schema_version=(
            "online_teaching_handoff_v2"
            if method == "online_handoff_v2"
            else "online_teaching_handoff_v1"
        ),
        public_prefix=public_prefix(task, public_policy),
        public_tools=deepcopy(tools),
        private_hint=hint,
        builder_policy=builder_policy,
    )
    handoff_view(ledger)
    return ledger


def _names(ledger: HandoffLedger) -> set[str]:
    names = []
    for tool in ledger.public_tools:
        if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
            raise ValueError("Handoff requires existing SDK function declarations")
        names.append(tool["function"].get("name"))
    if len(set(names)) != len(names) or not set(names) <= set(TOOLS) or "submit_patch" not in names:
        raise ValueError("Handoff SDK names are duplicated, unknown or lack submit_patch")
    if ledger.schema_version == "online_teaching_handoff_v2" and not {
        "read_file",
        "edit_file",
    } <= set(names):
        raise ValueError("Construction-only handoff requires read_file and edit_file")
    return set(names)


def _builder_names(ledger: HandoffLedger) -> set[str]:
    names = _names(ledger)
    return (
        names & CONSTRUCTION_SDK_TOOLS
        if ledger.schema_version == "online_teaching_handoff_v2"
        else names - {"submit_patch"}
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Handoff control repeats a JSON key")
        result[key] = value
    return result


def _completion(response: dict[str, Any]) -> int:
    usage = response.get("usage", {})
    if not isinstance(usage, dict):
        raise ValueError("Handoff requires actual provider usage")
    for key in ["prompt_tokens", "completion_tokens"]:
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise ValueError("Handoff requires complete actual provider usage")
    if usage["completion_tokens"] == 0:
        raise ValueError("Handoff response has no reported completion tokens")
    return usage["completion_tokens"]


def _response(
    response: dict[str, Any], names: set[str], *, builder: bool, final: bool, typed: bool = False
) -> tuple[Literal["action", "handoff", "final"], dict[str, Any]]:
    choices = response.get("choices", [])
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") not in {"stop", "tool_calls"}
    ):
        raise ValueError("Handoff response is missing, unfinished or truncated")
    raw = choices[0].get("message")
    if not isinstance(raw, dict) or raw.get("role") != "assistant":
        raise ValueError("Handoff response is not an actual assistant message")
    if builder and typed:
        calls = raw.get("tool_calls")
        if not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("Construction requires one SDK action or typed private handoff")
        function = calls[0].get("function") if isinstance(calls[0], dict) else None
        if isinstance(function, dict) and function.get("name") == "handoff_to_public":
            arguments = function.get("arguments")
            if (
                not isinstance(arguments, str)
                or json.loads(arguments, object_pairs_hook=_unique_object) != {}
            ):
                raise ValueError("Typed private handoff requires an original empty JSON object")
            message = normalize_response(
                response, names | {"handoff_to_public"}, final=False, minimum_reasoning=0
            )
            return "handoff", message
    if builder and not raw.get("tool_calls"):
        content = raw.get("content")
        if not isinstance(content, str):
            raise ValueError("Private handoff control requires original JSON text")
        control = json.loads(content, object_pairs_hook=_unique_object)
        if control != {"operation": "handoff_to_public"}:
            raise ValueError("Private handoff control has unknown fields or operation")
        message = normalize_response(response, names, final=True, minimum_reasoning=0)
        return "handoff", message
    message = normalize_response(response, names, final=final, minimum_reasoning=0)
    return ("final" if final else "action"), message


def handoff_view(ledger: HandoffLedger) -> HandoffView:
    """Validate phase/order/budgets and project whole fields; this does not authenticate origin."""
    ledger = HandoffLedger.model_validate(ledger.model_dump())
    names = _names(ledger)
    if [message.get("role") for message in ledger.public_prefix] != ["system", "user"]:
        raise ValueError("Handoff public prefix must contain only original instructions and issue")
    public = deepcopy(ledger.public_prefix)
    private = deepcopy(ledger.public_prefix)
    phase: Literal["builder", "public"] = "builder"
    pending = None
    submitted = finished = False
    turns = actions = builder_actions = completion = builder_completion = 0
    identifiers: set[str] = set()
    public_indices = []
    for event in ledger.events:
        if event.phase != phase or finished:
            raise ValueError("Handoff phase/order changed or an event follows the real final")
        message = deepcopy(event.message)
        if event.kind == "result":
            if (
                pending is None
                or event.request is not None
                or event.response is not None
                or message.get("role") != "tool"
                or message.get("tool_call_id") != pending["id"]
                or message.get("name") != pending["function"]["name"]
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError("Handoff observation is not the pending SDK result")
            public.append(message)
            if phase == "builder":
                private.append(deepcopy(message))
            pending = None
            continue
        if pending is not None or event.response is None or event.request is None:
            raise ValueError("Handoff model response precedes its pending observation or binding")
        builder = phase == "builder"
        kind, actual = _response(
            event.response,
            _builder_names(ledger) if builder else names,
            builder=builder,
            final=submitted,
            typed=ledger.schema_version == "online_teaching_handoff_v2",
        )
        if kind != event.kind or actual != message:
            raise ValueError("Handoff event differs from its original provider response")
        used = _completion(event.response)
        limit = event.request.get("max_tokens")
        if type(limit) is not int or used > limit:
            raise ValueError("Handoff provider completion exceeded the requested response ceiling")
        completion += used
        turns += 1
        if builder:
            builder_completion += used
        if completion > 8192 or builder_completion > 6144 or turns > 60:
            raise ValueError("Handoff combined source budget or public reserve exhausted")
        if kind == "handoff":
            if submitted or builder_actions == 0 or turns >= 59:
                raise ValueError(
                    "Handoff needs construction actions and room for public submit/final"
                )
            if message.get("tool_calls"):
                identifier = message["tool_calls"][0]["id"]
                if not identifier or identifier in identifiers:
                    raise ValueError("Private handoff identifier is empty or reused")
                identifiers.add(identifier)
            phase = "public"
            continue
        if kind == "final":
            if builder or not submitted or not message["content"].strip():
                raise ValueError("Handoff final precedes public submission")
            finished = True
        else:
            call = message["tool_calls"][0]
            if call["id"] in identifiers:
                raise ValueError("Handoff reuses a tool identifier")
            identifiers.add(call["id"])
            pending = deepcopy(call)
            actions += 1
            builder_actions += int(builder)
            if actions > 60 or builder_actions > 40:
                raise ValueError("Handoff SDK action budget exceeded")
            if call["function"]["name"] == "submit_patch":
                if builder or submitted:
                    raise ValueError("Builder or repeated submission is forbidden")
                submitted = True
        if builder:
            private.append(deepcopy(message))
            message.pop("reasoning_content", None)
            message["content"] = ""
        else:
            public_indices.append(len(public))
        public.append(message)
    return HandoffView(
        phase,
        public,
        private,
        pending,
        submitted,
        finished,
        turns,
        actions,
        builder_actions,
        completion,
        builder_completion,
        public_indices,
    )


def handoff_request(
    config: CollectionConfig, settings: NaturalSettings, ledger: HandoffLedger
) -> dict[str, Any]:
    """Build the next exact phase-specific request, never a post-hoc replacement explanation."""
    if settings.teaching_mode != "reference_solution" or settings.response_candidates != 1:
        raise ValueError("Handoff requires a declared single-response full-reference builder")
    if settings.thought_retention != "all":
        raise ValueError("Handoff cannot compose a different thought-retention transform")
    view = handoff_view(ledger)
    if view.pending_call is not None or view.finished or view.turns >= 60:
        raise ValueError("Handoff request is unavailable before a result or after completion")
    builder = view.phase == "builder"
    typed = ledger.schema_version == "online_teaching_handoff_v2"
    remaining = (6144 if builder else 8192) - view.completion_tokens
    if remaining <= 0:
        raise ValueError("Handoff source has no completion budget for another request")
    selected = settings if builder else settings.model_copy(update={"teaching_mode": "unassisted"})
    tools = [
        tool
        for tool in ledger.public_tools
        if not builder or tool["function"]["name"] in _builder_names(ledger)
    ]
    if builder and typed:
        tools = ([] if view.builder_tool_calls == 40 else tools) + [deepcopy(PRIVATE_HANDOFF)]
    request = public_generation_request(
        config,
        selected,
        view.private_builder_messages if builder else view.messages,
        tools,
        final=view.submitted or (builder and not typed and view.builder_tool_calls == 40),
        teaching_hint=ledger.private_hint if builder else None,
    )
    if builder:
        request["messages"][0]["content"] += "\n\n" + ledger.builder_policy
    request["max_tokens"] = min(settings.response_tokens, remaining)
    return request


def record_handoff_response(
    config: CollectionConfig,
    settings: NaturalSettings,
    ledger: HandoffLedger,
    request: dict[str, Any],
    response: dict[str, Any],
) -> HandoffLedger:
    """Bind actual response data before dispatch; invalid responses never imply a transition."""
    if request != handoff_request(config, settings, ledger):
        raise ValueError("Handoff request contains changed, private or future context")
    view = handoff_view(ledger)
    builder = view.phase == "builder"
    names = _builder_names(ledger) if builder else _names(ledger)
    kind, message = _response(
        response,
        names,
        builder=builder,
        final=view.submitted,
        typed=ledger.schema_version == "online_teaching_handoff_v2",
    )
    event = HandoffEvent(
        phase=view.phase,
        kind=kind,
        message=message,
        request=deepcopy(request),
        response=deepcopy(response),
    )
    result = ledger.model_copy(update={"events": [*ledger.events, event]}, deep=True)
    handoff_view(result)
    return result


def record_handoff_result(ledger: HandoffLedger, message: dict[str, Any]) -> HandoffLedger:
    """Retain one actual SDK observation without manufacturing a result for the private control."""
    view = handoff_view(ledger)
    event = HandoffEvent(phase=view.phase, kind="result", message=deepcopy(message))
    result = ledger.model_copy(update={"events": [*ledger.events, event]}, deep=True)
    handoff_view(result)
    return result


def audit_handoff_requests(
    config: CollectionConfig, settings: NaturalSettings, ledger: HandoffLedger
) -> dict[str, Any]:
    """Recompute every successful request; matching self-supplied data is not trusted provenance."""
    before = ledger.model_copy(update={"events": []}, deep=True)
    for event in ledger.events:
        if event.kind == "result":
            before = record_handoff_result(before, event.message)
        else:
            if event.request is None or event.response is None:
                raise ValueError("Handoff event lacks its original request/response")
            before = record_handoff_response(
                config, settings, before, event.request, event.response
            )
    view = handoff_view(before)
    if not view.finished or view.pending_call is not None or not view.public_model_message_indices:
        raise ValueError("Handoff audit requires a completed public continuation and real final")
    return {
        "schema": "online_teaching_handoff_data_audit_v1",
        "ledger_schema_version": ledger.schema_version,
        "source_sha256": json_digest(ledger.model_dump()),
        "projected_messages_sha256": json_digest(view.messages),
        "model_turns": view.turns,
        "sdk_actions": view.tool_calls,
        "builder_sdk_actions": view.builder_tool_calls,
        "source_completion_tokens": view.completion_tokens,
        "private_builder_completion_tokens": view.builder_completion_tokens,
        "public_model_message_indices": view.public_model_message_indices,
        "private_builder_text_and_control_omitted_as_whole_fields": True,
        "builder_actions_conditioning": "private_production_reference",
        "continuation_conditioning": "exact_projected_public_prefix",
        "data_consistency_not_origin_or_semantic_authentication": True,
        "fresh_execution_replay_quality_mask_stop_and_student_budget_audits_required": True,
        "training_qualified": False,
    }
