import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ConfigDict, Field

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

SELECTED_COMPLETION_LIMIT = 8192
ACTOR_FACTORY_COMPLETION_LIMIT = 16384
SELECTOR_COMPLETION_LIMIT = 16384
FINAL_RESERVE = 256
CANDIDATES = 2


class CurationEvent(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    kind: Literal["candidate", "selection", "result", "final"]
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None


class PublicCurationLedger(StrictRecord):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["public_candidate_curation_v1"] = "public_candidate_curation_v1"
    public_prefix: list[dict[str, Any]] = Field(min_length=2, max_length=2)
    original_issue: str
    public_tools: list[dict[str, Any]] = Field(min_length=2, max_length=len(TOOLS))
    private_hint: ReferenceSolutionHint
    selector_policy: str = Field(min_length=1)
    events: list[CurationEvent] = Field(default_factory=list, max_length=237)


@dataclass(frozen=True)
class CurationView:
    phase: Literal["candidates", "selection", "result", "final", "finished", "rejected"]
    messages: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    pending_call: dict[str, Any] | None
    selected_completion_tokens: int
    actor_factory_completion_tokens: int
    selector_completion_tokens: int
    turns: int
    sdk_actions: int
    selections: int


def new_public_curation(
    task: dict[str, Any],
    policy: str,
    tools: list[dict[str, Any]],
    hint: ReferenceSolutionHint,
    selector_policy: str,
) -> PublicCurationLedger:
    """Bind private selection data; actors will receive only the original public prefix."""
    require_hint_task(hint, task)
    if (
        hashlib.sha256(hint.production_reference.encode()).hexdigest()
        != hint.reference_patch_sha256
    ):
        raise ValueError("Curation reference bytes differ from their declared digest")
    ledger = PublicCurationLedger(
        public_prefix=public_prefix(task, policy),
        original_issue=task["problem_statement"],
        public_tools=deepcopy(tools),
        private_hint=hint,
        selector_policy=selector_policy,
    )
    curation_view(ledger)
    return ledger


def _names(ledger: PublicCurationLedger) -> set[str]:
    names = [tool.get("function", {}).get("name") for tool in ledger.public_tools]
    if (
        any(tool.get("type") != "function" for tool in ledger.public_tools)
        or len(set(names)) != len(names)
        or not set(names) <= set(TOOLS)
        or "submit_patch" not in names
    ):
        raise ValueError(
            "Curation requires unique original SDK declarations including submit_patch"
        )
    return set(names)


def _completion(response: dict[str, Any]) -> int:
    usage = response.get("usage")
    if not isinstance(usage, dict) or any(
        type(usage.get(key)) is not int or usage[key] < 0
        for key in ["prompt_tokens", "completion_tokens"]
    ):
        raise ValueError("Curation requires complete nonnegative original provider usage")
    return usage["completion_tokens"]


def _raw_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") not in {"stop", "tool_calls"}
        or not isinstance(choices[0].get("message"), dict)
        or choices[0]["message"].get("role") != "assistant"
    ):
        raise ValueError("Curation response is missing, truncated or not an assistant response")
    raw = choices[0]["message"]
    if (
        raw.get("reasoning")
        and raw.get("reasoning_content")
        and (raw["reasoning"] != raw["reasoning_content"])
    ):
        raise ValueError("Curation response has conflicting original native reasoning fields")
    return raw


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Selector repeats a JSON key")
        result[key] = value
    return result


def _selection(response: dict[str, Any]) -> str:
    raw = _raw_message(response)
    if raw.get("tool_calls") or not isinstance(raw.get("content"), str):
        raise ValueError("Selector may only return one closed JSON choice")
    value = json.loads(raw["content"], object_pairs_hook=_unique)
    if (
        not isinstance(value, dict)
        or set(value) != {"choice"}
        or value["choice"] not in ["candidate_0", "candidate_1", "reject_all"]
    ):
        raise ValueError("Selector choice is unknown or has extra fields")
    return value["choice"]


def curation_view(ledger: PublicCurationLedger) -> CurationView:
    """Reconstruct selection and execution boundaries from original response objects."""
    names = _names(ledger)
    messages = deepcopy(ledger.public_prefix)
    phase = "candidates"
    candidates: list[dict[str, Any]] = []
    candidate_costs: list[int] = []
    pending = None
    selected = actor = selector = turns = sdk = selections = 0
    response_ids: set[str] = set()
    kept_call_ids: set[str] = set()
    for event in ledger.events:
        if event.kind == "result":
            observation = event.observation
            if phase != "result" or pending is None or observation is None:
                raise ValueError("SDK result has no selected pending action")
            expected = {
                "role": "tool",
                "tool_call_id": pending["id"],
                "name": pending["function"]["name"],
                "content": observation.get("content"),
            }
            if observation != expected or not isinstance(expected["content"], str):
                raise ValueError("SDK result differs from the selected action binding")
            if event.request is not None or event.response is not None:
                raise ValueError("SDK observation cannot invent a provider response")
            messages.append(deepcopy(observation))
            phase = "final" if pending["function"]["name"] == "submit_patch" else "candidates"
            pending = None
            sdk += 1
            continue
        if event.request is None or event.response is None or event.observation is not None:
            raise ValueError("Curation model event lacks original provider data")
        response = event.response
        identifier = response.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in response_ids:
            raise ValueError("Curation provider response IDs are missing or reused")
        response_ids.add(identifier)
        used = _completion(response)
        ceiling = event.request.get("max_tokens")
        if type(ceiling) is not int or used > ceiling:
            raise ValueError("Curation completion exceeds its actual request ceiling")
        if event.kind == "candidate":
            if phase != "candidates" or turns >= 59:
                raise ValueError("Candidate generated outside its pre-execution boundary")
            _raw_message(response)
            message = normalize_response(response, names, final=False, minimum_reasoning=0)
            candidates.append(message)
            candidate_costs.append(used)
            actor += used
            if len(candidates) == CANDIDATES:
                phase = "selection"
        elif event.kind == "selection":
            if phase != "selection" or len(candidates) != CANDIDATES:
                raise ValueError("Selection needs two complete unexecuted public candidates")
            choice = _selection(response)
            selector += used
            selections += 1
            if choice == "reject_all":
                phase = "rejected"
            else:
                index = int(choice[-1])
                message = candidates[index]
                pending = message["tool_calls"][0]
                if not pending["id"] or pending["id"] in kept_call_ids:
                    raise ValueError("Selected SDK call IDs are missing or reused")
                kept_call_ids.add(pending["id"])
                messages.append(deepcopy(message))
                selected += candidate_costs[index]
                turns += 1
                phase = "result"
            candidates = []
            candidate_costs = []
        elif event.kind == "final":
            if phase != "final":
                raise ValueError("Real final response requires one completed actual submit")
            _raw_message(response)
            messages.append(normalize_response(response, names, final=True, minimum_reasoning=0))
            actor += used
            selected += used
            turns += 1
            phase = "finished"
        if (
            selected > SELECTED_COMPLETION_LIMIT
            or actor > ACTOR_FACTORY_COMPLETION_LIMIT
            or selector > SELECTOR_COMPLETION_LIMIT
            or turns > 60
        ):
            raise ValueError("Curation selected or factory budget exceeded")
    return CurationView(
        phase, messages, candidates, pending, selected, actor, selector, turns, sdk, selections
    )


def curation_request(
    config: CollectionConfig, settings: NaturalSettings, ledger: PublicCurationLedger
) -> dict[str, Any]:
    """Build the exact next request; private curation never becomes actor conditioning."""
    if (
        settings.teaching_mode != "unassisted"
        or settings.response_candidates != 1
        or settings.factual_response_selection
    ):
        raise ValueError("Curation actors require an explicit unassisted single-response profile")
    view = curation_view(ledger)
    if view.phase == "selection":
        remaining = SELECTOR_COMPLETION_LIMIT - view.selector_completion_tokens
        if remaining < 1:
            raise ValueError("Private selector completion budget exhausted")
        return {
            "model": config.model,
            "messages": [
                {"role": "system", "content": ledger.selector_policy},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "production_reference": ledger.private_hint.production_reference,
                            "public_prefix": view.messages,
                            "unexecuted_candidates": [
                                {"candidate_id": f"candidate_{index}", "message": message}
                                for index, message in enumerate(view.candidates)
                            ],
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": min(512, remaining),
            "stream": False,
            **teacher_options(config, "low"),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "public_candidate_choice_v1",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "choice": {"enum": ["candidate_0", "candidate_1", "reject_all"]}
                        },
                        "required": ["choice"],
                        "additionalProperties": False,
                    },
                },
            },
        }
    if view.phase not in {"candidates", "final"}:
        raise ValueError("No model call is allowed at this curation boundary")
    final = view.phase == "final"
    reserve = 0 if final else FINAL_RESERVE
    selected_room = SELECTED_COMPLETION_LIMIT - view.selected_completion_tokens - reserve
    factory_room = ACTOR_FACTORY_COMPLETION_LIMIT - view.actor_factory_completion_tokens - reserve
    slots = 1 if final else CANDIDATES - len(view.candidates)
    ceiling = min(settings.response_tokens, selected_room, factory_room // slots)
    if ceiling < 1 or (not final and view.turns >= 59):
        raise ValueError("Public actor budget exhausted without inferring a submit or final")
    request = public_generation_request(
        config, settings, view.messages, ledger.public_tools, final=final
    )
    request["max_tokens"] = ceiling
    return request


def record_curation_response(
    config: CollectionConfig,
    settings: NaturalSettings,
    ledger: PublicCurationLedger,
    request: dict[str, Any],
    response: dict[str, Any],
) -> PublicCurationLedger:
    if request != curation_request(config, settings, ledger):
        raise ValueError("Curation request differs from its exact causal phase input")
    phase = curation_view(ledger).phase
    if phase == "candidates":
        _raw_message(response)
        normalize_response(
            response,
            _names(ledger),
            final=False,
            minimum_reasoning=settings.minimum_reasoning_characters,
        )
    kind = "selection" if phase == "selection" else "final" if phase == "final" else "candidate"
    event = CurationEvent(kind=kind, request=deepcopy(request), response=deepcopy(response))
    result = ledger.model_copy(update={"events": [*ledger.events, event]})
    curation_view(result)
    return result


def record_curation_result(
    ledger: PublicCurationLedger, observation: dict[str, Any]
) -> PublicCurationLedger:
    event = CurationEvent(kind="result", observation=deepcopy(observation))
    result = ledger.model_copy(update={"events": [*ledger.events, event]})
    curation_view(result)
    return result


def audit_curation_requests(
    config: CollectionConfig, settings: NaturalSettings, ledger: PublicCurationLedger
) -> dict[str, Any]:
    """Recompute every causal request; consistent supplied data is not authenticated truth."""
    before = ledger.model_copy(update={"events": []})
    for event in ledger.events:
        if event.kind == "result":
            if event.observation is None:
                raise ValueError("Missing curation SDK observation")
            before = record_curation_result(before, event.observation)
        else:
            if event.request is None or event.response is None:
                raise ValueError("Missing curation provider data")
            before = record_curation_response(
                config, settings, before, event.request, event.response
            )
            if before.events[-1] != event:
                raise ValueError("Curation event phase was relabeled")
    view = curation_view(before)
    return {
        "complete": view.phase == "finished",
        "phase": view.phase,
        "actor_requests": sum(event.kind in {"candidate", "final"} for event in ledger.events),
        "selector_requests": view.selections,
        "selected_completion_tokens": view.selected_completion_tokens,
        "actor_factory_completion_tokens": view.actor_factory_completion_tokens,
        "selector_completion_tokens": view.selector_completion_tokens,
        "selected_turns": view.turns,
        "sdk_actions": view.sdk_actions,
        "actor_requests_exact_public_prefix": True,
        "selection_is_privileged_conditioning": True,
        "normal_existing_argument_canonicalization": True,
        "authenticated_origin_or_semantic_truth": False,
        "training_qualified": False,
        "accepted": False,
    }
