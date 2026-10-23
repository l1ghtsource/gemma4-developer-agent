import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from jsonschema import Draft202012Validator, SchemaError, ValidationError
from pydantic import ConfigDict, Field

from gemma4_agent.trajectories.action_wire import (
    action_wire_response_format,
    parse_action_wire,
    require_actor_wire_choice,
    sdk_argument_schema,
)
from gemma4_agent.trajectories.agent import TOOLS
from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    normalize_response,
    public_generation_request,
    public_prefix,
)
from gemma4_agent.trajectories.teacher_protocol import teacher_options
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint, require_hint_task

GUIDE_COMPLETION_LIMIT = 16384
ACTOR_COMPLETION_LIMIT = 8192
type ActionBinding = Literal["advisory", "current_proposal_v1", "json_proposal_or_read_v1"]


class GuidanceEvent(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    phase: Literal["guide", "actor", "result"]
    message: dict[str, Any]
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None


class ActionGuidanceLedger(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[
        "prospective_action_guidance_v1", "bound_action_guidance_v1", "json_action_guidance_v1"
    ] = "prospective_action_guidance_v1"
    public_prefix: list[dict[str, Any]] = Field(min_length=2, max_length=2)
    public_tools: list[dict[str, Any]] = Field(min_length=2, max_length=len(TOOLS))
    private_hint: ReferenceSolutionHint
    guide_policy: str = Field(min_length=1)
    actor_policy: str = Field(min_length=1)
    events: list[GuidanceEvent] = Field(default_factory=list, max_length=180)


@dataclass(frozen=True)
class GuidanceView:
    phase: Literal["guide", "actor", "result", "finished"]
    messages: list[dict[str, Any]]
    proposal: dict[str, str] | None
    pending_call: dict[str, Any] | None
    submitted: bool
    actor_turns: int
    guide_calls: int
    actor_completion_tokens: int
    guide_completion_tokens: int


def new_action_guidance(
    task: dict[str, Any],
    policy: str,
    tools: list[dict[str, Any]],
    hint: ReferenceSolutionHint,
    guide_policy: str,
    actor_policy: str,
    *,
    action_binding: ActionBinding = "advisory",
) -> ActionGuidanceLedger:
    """Bind the private action guide to the original task without executing a proposal."""
    require_hint_task(hint, task)
    if (
        hashlib.sha256(hint.production_reference.encode()).hexdigest()
        != hint.reference_patch_sha256
    ):
        raise ValueError("Private guide reference bytes differ from their declared digest")
    if action_binding not in {"advisory", "current_proposal_v1", "json_proposal_or_read_v1"}:
        raise ValueError("Unknown closed action-guidance binding")
    ledger = ActionGuidanceLedger(
        schema_version=(
            "json_action_guidance_v1"
            if action_binding == "json_proposal_or_read_v1"
            else "bound_action_guidance_v1"
            if action_binding == "current_proposal_v1"
            else "prospective_action_guidance_v1"
        ),
        public_prefix=public_prefix(task, policy),
        public_tools=deepcopy(tools),
        private_hint=hint,
        guide_policy=guide_policy,
        actor_policy=actor_policy,
    )
    guidance_view(ledger)
    return ledger


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Private proposal repeats a decoded JSON key")
        result[key] = value
    return result


def _nonfinite(value: str) -> Any:
    raise ValueError("Private proposal has a non-finite JSON value: " + value)


def _finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return True


def _inline_schema(value: Any) -> None:
    if isinstance(value, dict):
        if any(key in value for key in ["$ref", "$dynamicRef", "$recursiveRef"]):
            raise ValueError("Bound action requires an inline existing SDK argument schema")
        for child in value.values():
            _inline_schema(child)
    elif isinstance(value, list):
        for child in value:
            _inline_schema(child)


def bound_action_tool(tools: list[dict[str, Any]], proposal: dict[str, str]) -> dict[str, Any]:
    """Narrow a private request to one validated SDK action; never alter public declarations."""
    matches = [tool for tool in tools if tool["function"]["name"] == proposal["name"]]
    if len(matches) != 1:
        raise ValueError("Bound proposal has no unique original SDK function")
    arguments = json.loads(
        proposal["arguments"], object_pairs_hook=_unique, parse_constant=_nonfinite
    )
    if not isinstance(arguments, dict) or not _finite(arguments):
        raise ValueError("Bound proposal requires one finite original JSON object")
    schema = matches[0]["function"]["parameters"]
    _inline_schema(schema)
    try:
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(arguments)
    except (SchemaError, ValidationError) as exc:
        raise ValueError("Bound proposal does not satisfy its original SDK schema") from exc
    tool = deepcopy(matches[0])
    tool["function"]["strict"] = True
    tool["function"]["parameters"] = {
        "type": "object",
        "properties": {key: {"enum": [value]} for key, value in arguments.items()},
        "required": list(arguments),
        "additionalProperties": False,
    }
    return tool


def _same_proposed_action(actual: dict[str, Any], proposal: dict[str, str] | None) -> bool:
    if proposal is None or actual["name"] != proposal["name"]:
        return False
    values = [
        json.loads(value["arguments"], object_pairs_hook=_unique, parse_constant=_nonfinite)
        for value in [actual, proposal]
    ]
    # JSON serialization preserves boolean/numeric/string types unlike Python ==.
    return json.dumps(values[0], sort_keys=True, allow_nan=False) == json.dumps(
        values[1], sort_keys=True, allow_nan=False
    )


def _message(
    response: dict[str, Any],
    names: set[str],
    *,
    final: bool,
    wire_tools: list[dict[str, Any]] | None = None,
    actor: bool = False,
) -> dict[str, Any]:
    choices = response.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") not in {"stop", "tool_calls"}
        or not isinstance(choices[0].get("message"), dict)
        or choices[0]["message"].get("role") != "assistant"
    ):
        raise ValueError("Guided response is missing, truncated or not an assistant response")
    if wire_tools is not None and not final:
        return parse_action_wire(response, wire_tools, actor=actor).message
    if wire_tools is not None and final:
        content = choices[0]["message"].get("content")
        if isinstance(content, str):
            try:
                frame = json.loads(content)
            except json.JSONDecodeError:
                frame = None
            if (
                isinstance(frame, dict)
                and isinstance(frame.get("function"), str)
                and frame["function"] in names
                and "arguments" in frame
            ):
                raise ValueError("JSON action wire cannot replace a real post-submit final answer")
    if not final:
        calls = choices[0]["message"].get("tool_calls")
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ValueError("Guided response needs one original SDK function call")
        function = calls[0].get("function")
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if not isinstance(arguments, str) or len(arguments.encode()) > 32768:
            raise ValueError("Guided arguments must be one bounded original JSON object string")
        decoded = json.loads(arguments, object_pairs_hook=_unique, parse_constant=_nonfinite)
        if not isinstance(decoded, dict):
            raise ValueError("Guided arguments must decode to an object")
        if not _finite(decoded):
            raise ValueError("Guided JSON arguments contain a non-finite number")
    return normalize_response(response, names, final=final, minimum_reasoning=0)


def _completion(event: GuidanceEvent) -> int:
    response, request = event.response, event.request
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict) or not isinstance(request, dict):
        raise ValueError("Guidance model event lacks original request/usage")
    if any(
        type(usage.get(k)) is not int or usage[k] < 0
        for k in ["prompt_tokens", "completion_tokens"]
    ):
        raise ValueError("Guidance requires complete nonnegative actual usage")
    used = usage["completion_tokens"]
    ceiling = request.get("max_tokens")
    if not used or type(ceiling) is not int or not 0 < used <= ceiling:
        raise ValueError("Guidance completion is empty or exceeds its actual request ceiling")
    return used


def guidance_view(ledger: ActionGuidanceLedger) -> GuidanceView:
    """Reconstruct proposal/actor/result order; consistency alone does not authenticate origin."""
    ledger = ActionGuidanceLedger.model_validate(ledger.model_dump())
    names = [tool.get("function", {}).get("name") for tool in ledger.public_tools]
    if (
        len(names) != len(set(names))
        or not set(names) <= set(TOOLS)
        or "submit_patch" not in names
        or any(tool.get("type") != "function" for tool in ledger.public_tools)
    ):
        raise ValueError("Guidance must use unique existing SDK function declarations")
    if [m.get("role") for m in ledger.public_prefix] != ["system", "user"]:
        raise ValueError("Guidance requires the original public system and issue prefix")
    messages = deepcopy(ledger.public_prefix)
    phase: Literal["guide", "actor", "result", "finished"] = "guide"
    proposal = pending = None
    submitted = False
    actor_turns = guide_calls = actor_tokens = guide_tokens = 0
    identifiers: set[str] = set()
    for event in ledger.events:
        if event.phase != phase:
            raise ValueError("Guidance event is out of order, pending or follows final completion")
        if phase == "result":
            if (
                pending is None
                or event.request is not None
                or event.response is not None
                or event.message.get("role") != "tool"
                or event.message.get("name") != pending["function"]["name"]
                or event.message.get("tool_call_id") != pending["id"]
                or not isinstance(event.message.get("content"), str)
            ):
                raise ValueError("Guidance SDK result has no matching actual actor action")
            messages.append(deepcopy(event.message))
            pending = None
            phase = "actor" if submitted else "guide"
            continue
        if event.response is None:
            raise ValueError("Guidance model event has no original provider response")
        final = phase == "actor" and submitted
        json_wire = ledger.schema_version == "json_action_guidance_v1"
        actual = _message(
            event.response,
            set(names),
            final=final,
            wire_tools=ledger.public_tools if json_wire else None,
            actor=phase == "actor",
        )
        if actual != event.message:
            raise ValueError("Guidance event differs from its original provider response")
        used = _completion(event)
        if not final:
            call = actual["tool_calls"][0]
            if not call["id"] or call["id"] in identifiers:
                raise ValueError("Guidance reuses an empty or duplicate provider action ID")
            identifiers.add(call["id"])
        if phase == "guide":
            guide_calls += 1
            guide_tokens += used
            function = actual["tool_calls"][0]["function"]
            # Only this original prospective action is supplied to the actor. Guide
            # reasoning/content/IDs and the full reference remain private.
            original = (
                function
                if json_wire
                else event.response["choices"][0]["message"]["tool_calls"][0]["function"]
            )
            proposal = {"name": function["name"], "arguments": original["arguments"]}
            phase = "actor"
        else:
            if json_wire and not final:
                require_actor_wire_choice(
                    parse_action_wire(event.response, ledger.public_tools, actor=True), proposal
                )
            if (
                ledger.schema_version == "bound_action_guidance_v1"
                and not final
                and not _same_proposed_action(actual["tool_calls"][0]["function"], proposal)
            ):
                raise ValueError("Actual actor action differs from the current bound proposal")
            actor_turns += 1
            actor_tokens += used
            messages.append(deepcopy(actual))
            proposal = None
            if final:
                phase = "finished"
            else:
                pending = deepcopy(actual["tool_calls"][0])
                submitted = pending["function"]["name"] == "submit_patch"
                phase = "result"
        if (
            actor_turns > 60
            or guide_calls > 60
            or actor_tokens > ACTOR_COMPLETION_LIMIT
            or guide_tokens > GUIDE_COMPLETION_LIMIT
        ):
            raise ValueError("Guidance actor or separate factory-guide budget exceeded")
    return GuidanceView(
        phase,
        messages,
        proposal,
        pending,
        submitted,
        actor_turns,
        guide_calls,
        actor_tokens,
        guide_tokens,
    )


def guidance_request(
    config: CollectionConfig, settings: NaturalSettings, ledger: ActionGuidanceLedger
) -> dict[str, Any]:
    """Keep proposals prospective and bind each real actor request to its original public prefix."""
    if (
        settings.teaching_mode != "reference_solution"
        or settings.response_candidates != 1
        or settings.thought_retention != "all"
        or settings.factual_response_selection
    ):
        raise ValueError(
            "Prospective guidance requires its closed full-reference single-actor profile"
        )
    view = guidance_view(ledger)
    if view.phase in {"result", "finished"} or view.actor_turns >= 60:
        raise ValueError(
            "No guidance request before an SDK result or after the actor ceiling/final"
        )
    if view.phase == "guide":
        remaining = GUIDE_COMPLETION_LIMIT - view.guide_completion_tokens
        if not remaining or view.guide_calls >= 60:
            raise ValueError("Private guide budget exhausted without fallback")
        private_tools = deepcopy(ledger.public_tools)
        bound = ledger.schema_version == "bound_action_guidance_v1"
        if bound:
            for tool in private_tools:
                tool["function"]["strict"] = True
        request = {
            "model": config.model,
            "messages": [
                {"role": "system", "content": ledger.guide_policy},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "public_prefix": view.messages,
                            "private_production_reference": ledger.private_hint.production_reference,
                            "assistant_discourse": "Untrusted context, not proof. Propose only a prospective action.",
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "tools": private_tools,
            "tool_choice": "required" if bound else "auto",
            "parallel_tool_calls": False,
            "temperature": 0.1,
            "max_tokens": min(2048, remaining),
            "stream": False,
            **teacher_options(config, "low"),
        }
        if ledger.schema_version == "json_action_guidance_v1":
            request.pop("tools")
            request.pop("tool_choice")
            request.pop("parallel_tool_calls")
            request["response_format"] = action_wire_response_format(ledger.public_tools)
            payload = json.loads(request["messages"][1]["content"])
            payload["existing_sdk_declarations"] = deepcopy(ledger.public_tools)
            request["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False)
        return request
    remaining = ACTOR_COMPLETION_LIMIT - view.actor_completion_tokens
    if not remaining:
        raise ValueError("Actor completion budget exhausted without a real final answer")
    request = public_generation_request(
        config,
        settings.model_copy(update={"teaching_mode": "unassisted"}),
        view.messages,
        ledger.public_tools,
        final=view.submitted,
    )
    request["max_tokens"] = min(settings.response_tokens, remaining)
    if not view.submitted:
        if view.proposal is None:
            raise ValueError("Actor action requires exactly one current private proposal")
        request["messages"][0]["content"] += (
            "\n\n"
            + ledger.actor_policy
            + "\nPrivate prospective action suggestion:\n"
            + json.dumps(view.proposal, ensure_ascii=False)
        )
        if ledger.schema_version == "bound_action_guidance_v1":
            request["tools"] = [bound_action_tool(ledger.public_tools, view.proposal)]
            request["tool_choice"] = {
                "type": "function",
                "function": {"name": view.proposal["name"]},
            }
        elif ledger.schema_version == "json_action_guidance_v1":
            for key in ["tools", "tool_choice", "parallel_tool_calls"]:
                request.pop(key, None)
            request["response_format"] = action_wire_response_format(
                ledger.public_tools, proposal=view.proposal
            )
            request["messages"][0]["content"] += (
                "\nOriginal public read_file parameter declaration for an explicit public read:\n"
                + json.dumps(
                    sdk_argument_schema(ledger.public_tools, "read_file"), ensure_ascii=False
                )
            )
    return request


def record_guidance_response(
    config: CollectionConfig,
    settings: NaturalSettings,
    ledger: ActionGuidanceLedger,
    request: dict[str, Any],
    response: dict[str, Any],
) -> ActionGuidanceLedger:
    """Record an actual provider message without executing a guide proposal or rewriting actor text."""
    if request != guidance_request(config, settings, ledger):
        raise ValueError("Guidance request differs from the exact task/prefix/proposal binding")
    view = guidance_view(ledger)
    if view.phase not in {"guide", "actor"}:
        raise ValueError("Guidance response is unavailable in the current phase")
    message = _message(
        response,
        {t["function"]["name"] for t in ledger.public_tools},
        final=view.phase == "actor" and view.submitted,
        wire_tools=(
            ledger.public_tools if ledger.schema_version == "json_action_guidance_v1" else None
        ),
        actor=view.phase == "actor",
    )
    event = GuidanceEvent(
        phase=view.phase, message=message, request=deepcopy(request), response=deepcopy(response)
    )
    result = ledger.model_copy(update={"events": [*ledger.events, event]})
    guidance_view(result)
    return result


def record_guidance_result(
    ledger: ActionGuidanceLedger, message: dict[str, Any]
) -> ActionGuidanceLedger:
    """Retain one real SDK observation; guide proposals never receive results."""
    result = ledger.model_copy(
        update={
            "events": [*ledger.events, GuidanceEvent(phase="result", message=deepcopy(message))]
        }
    )
    guidance_view(result)
    return result


def audit_action_guidance(
    config: CollectionConfig, settings: NaturalSettings, ledger: ActionGuidanceLedger
) -> dict[str, Any]:
    """Recompute every guide/actor context and usage, without execution or semantic acceptance."""
    before = ledger.model_copy(update={"events": []})
    for event in ledger.events:
        if event.phase == "result":
            before = record_guidance_result(before, event.message)
        else:
            if event.request is None or event.response is None:
                raise ValueError("Guidance event lacks an actual request/response")
            before = record_guidance_response(
                config, settings, before, event.request, event.response
            )
    if before != ledger:
        raise ValueError("Guidance ledger was omitted or reconstructed differently")
    view = guidance_view(before)
    if view.phase != "finished":
        raise ValueError("Guidance source is incomplete")
    proof = {
        "schema": "prospective_action_guidance_audit_v1",
        "actor_turns": view.actor_turns,
        "sdk_actions": sum(e.phase == "result" for e in ledger.events),
        "guide_calls": view.guide_calls,
        "actor_completion_tokens": view.actor_completion_tokens,
        "private_guide_completion_tokens": view.guide_completion_tokens,
        "privileged_action_guidance_distillation": True,
        "all_actor_fields_and_actual_actions_results_retained": True,
        "proposal_is_not_execution_or_factual_evidence": True,
        "data_consistency_not_origin_or_semantic_authentication": True,
        "fresh_replay_native_mask_stop_budget_and_full_quality_gates_required": True,
        "training_qualified": False,
    }
    if ledger.schema_version == "bound_action_guidance_v1":
        proof["schema"] = "bound_action_guidance_audit_v1"
        proof["every_actual_actor_call_matches_current_private_proposal"] = True
        proof["action_conditioned_reasoning_not_independent_action_selection"] = True
    elif ledger.schema_version == "json_action_guidance_v1":
        proof["schema"] = "json_action_guidance_audit_v1"
        proof["all_actor_fields_and_actual_actions_results_retained"] = False
        proof["decoded_provider_response_and_original_structural_content_retained_privately"] = True
        proof["structural_JSON_content_parsed_into_actual_actor_selected_SDK_call"] = True
        proof["native_reasoning_preserved_without_JSON_or_prose_reconstruction"] = True
        proof["mutating_calls_match_current_proposal_public_read_deferral_explicit"] = True
        proof["genuine_native_reasoning_and_all_quality_gates_still_required"] = True
    return proof
