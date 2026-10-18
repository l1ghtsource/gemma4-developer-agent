import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

SCHEMA = "codex_observable_demonstration_v1"
RATIONALE_PROFILE = "observable_action_rationale_v1"
SDK_NAMES = frozenset(
    {
        "run_command",
        "read_file",
        "edit_file",
        "write_file",
        "get_status",
        "submit_patch",
        "get_code_neighbors",
        "search_similar_code",
    }
)
_HEADER_KEYS = {
    "schema_version",
    "rationale_profile",
    "task_id",
    "task_packet_sha256",
    "agent_run_id",
    "public_prefix",
    "tools",
    "max_rationale_chars",
}


@dataclass(frozen=True)
class DemonstrationView:
    messages: list[dict[str, Any]]
    pending_call: dict[str, Any] | None
    submitted: bool
    finished: bool
    actions: int
    head_sha256: str


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be original nonblank text")
    return value


def _object(value: Any, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} has missing or unexpected fields")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Original tool arguments repeat a JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError(f"Tool arguments contain nonfinite JSON: {value}")


def _header(journal: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    _object(journal, _HEADER_KEYS | {"events"}, "Demonstration journal")
    if journal["schema_version"] != SCHEMA or journal["rationale_profile"] != RATIONALE_PROFILE:
        raise ValueError("Unknown observable demonstration profile")
    for key in ["task_id", "agent_run_id"]:
        _text(journal[key], key)
    packet = journal["task_packet_sha256"]
    if (
        not isinstance(packet, str)
        or len(packet) != 64
        or any(c not in "0123456789abcdef" for c in packet)
    ):
        raise ValueError("Task packet requires its original SHA-256")
    bound = journal["max_rationale_chars"]
    if type(bound) is not int or bound <= 0:
        raise ValueError("The declared rationale character bound must be positive")
    prefix = journal["public_prefix"]
    if not isinstance(prefix, list) or len(prefix) != 2:
        raise ValueError("Public prefix must be the original system policy and user issue")
    for message, role in zip(prefix, ["system", "user"], strict=True):
        _object(message, {"role", "content"}, "Public prefix message")
        if message["role"] != role:
            raise ValueError("Public prefix roles are not system/user")
        _text(message["content"], "Public prefix content")
    tools = journal["tools"]
    if not isinstance(tools, list) or not tools:
        raise ValueError("Original SDK declarations are required")
    names = set()
    for tool in tools:
        _object(tool, {"type", "function"}, "SDK declaration")
        function = tool["function"]
        if tool["type"] != "function" or not isinstance(function, dict):
            raise ValueError("Only existing SDK function declarations are supported")
        name = function.get("name")
        if not isinstance(name, str) or name not in SDK_NAMES or name in names:
            raise ValueError("SDK declaration is unknown or duplicated")
        if not isinstance(function.get("parameters"), dict):
            raise ValueError("SDK declaration lacks its original parameter schema")
        names.add(name)
    if "submit_patch" not in names:
        raise ValueError("Original declarations must include terminal submit_patch")
    if not isinstance(journal["events"], list):
        raise ValueError("Journal events must be a list")
    header = {key: deepcopy(journal[key]) for key in _HEADER_KEYS}
    _digest(header)
    return header, names


def new_demonstration(
    *,
    task_id: str,
    task_packet_sha256: str,
    agent_run_id: str,
    public_prefix: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_rationale_chars: int = 2000,
) -> dict[str, Any]:
    """Start a data journal without running a model, tool, program or filesystem operation."""
    journal = {
        "schema_version": SCHEMA,
        "rationale_profile": RATIONALE_PROFILE,
        "task_id": task_id,
        "task_packet_sha256": task_packet_sha256,
        "agent_run_id": agent_run_id,
        "public_prefix": deepcopy(public_prefix),
        "tools": deepcopy(tools),
        "max_rationale_chars": max_rationale_chars,
        "events": [],
    }
    demonstration_view(journal)
    return journal


def _action(message: Any, names: set[str], rationale_bound: int) -> dict[str, Any]:
    _object(message, {"role", "content", "tool_calls"}, "Original assistant action")
    if message["role"] != "assistant":
        raise ValueError("Action must be an original assistant response")
    rationale = _text(message["content"], "Observable pre-action rationale")
    if len(rationale) > rationale_bound:
        raise ValueError("Observable rationale exceeds its declared character bound")
    calls = message["tool_calls"]
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("An observable action requires exactly one original SDK call")
    call = _object(calls[0], {"id", "type", "function"}, "Original SDK call")
    _text(call["id"], "Original call ID")
    function = _object(call["function"], {"name", "arguments"}, "Original SDK function")
    if (
        call["type"] != "function"
        or not isinstance(function["name"], str)
        or function["name"] not in names
    ):
        raise ValueError("Action is not one of the original declared SDK functions")
    arguments = _text(function["arguments"], "Original JSON argument string")
    decoded = json.loads(
        arguments, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )
    if not isinstance(decoded, dict):
        raise ValueError("Original SDK arguments must decode to a JSON object")
    _digest(decoded)
    return call


def demonstration_view(journal: dict[str, Any]) -> DemonstrationView:
    """Check internal order and digests; matching self-authored data does not prove origin."""
    header, names = _header(journal)
    messages = deepcopy(journal["public_prefix"])
    head = _digest(header)
    pending = None
    submitted = finished = False
    identifiers = set()
    actions = 0
    for index, event in enumerate(journal["events"]):
        _object(
            event,
            {
                "index",
                "kind",
                "message",
                "capture_ref",
                "context_sha256",
                "previous_sha256",
                "sha256",
            },
            "Journal event",
        )
        if finished:
            raise ValueError("No event is allowed after the real final answer")
        if type(event["index"]) is not int or event["index"] != index:
            raise ValueError("Journal event order changed")
        _text(event["capture_ref"], "External capture reference")
        if event["previous_sha256"] != head or event["context_sha256"] != _digest(messages):
            raise ValueError("Journal event does not bind its original causal prefix")
        payload = {key: value for key, value in event.items() if key != "sha256"}
        if event["sha256"] != _digest(payload):
            raise ValueError("Journal event digest changed")
        message = event["message"]
        if event["kind"] == "assistant_action":
            if pending is not None or submitted:
                raise ValueError("Action cannot precede a pending result or follow submit_patch")
            call = _action(message, names, journal["max_rationale_chars"])
            if call["id"] in identifiers:
                raise ValueError("Original SDK call IDs must be unique")
            identifiers.add(call["id"])
            pending = deepcopy(call)
            submitted = call["function"]["name"] == "submit_patch"
            actions += 1
        elif event["kind"] == "tool_result":
            _object(message, {"role", "tool_call_id", "name", "content"}, "External SDK result")
            if pending is None or message["role"] != "tool":
                raise ValueError("An actual result must follow one pending SDK call")
            if (
                message["tool_call_id"] != pending["id"]
                or message["name"] != pending["function"]["name"]
                or not isinstance(message["content"], str)
            ):
                raise ValueError("External result does not match the original SDK call")
            pending = None
        elif event["kind"] == "assistant_final":
            _object(message, {"role", "content"}, "Original final answer")
            if not submitted or pending is not None or message["role"] != "assistant":
                raise ValueError("Final requires terminal submit_patch and its actual result")
            _text(message["content"], "Real final answer")
            finished = True
        else:
            raise ValueError("Unknown journal event kind")
        messages.append(deepcopy(message))
        head = event["sha256"]
    return DemonstrationView(messages, pending, submitted, finished, actions, head)


def _record(
    journal: dict[str, Any], kind: str, message: dict[str, Any], capture_ref: str
) -> dict[str, Any]:
    view = demonstration_view(journal)
    event = {
        "index": len(journal["events"]),
        "kind": kind,
        "message": deepcopy(message),
        "capture_ref": capture_ref,
        "context_sha256": _digest(view.messages),
        "previous_sha256": view.head_sha256,
    }
    event["sha256"] = _digest(event)
    updated = deepcopy(journal)
    updated["events"].append(event)
    demonstration_view(updated)
    return updated


def record_demonstration_action(
    journal: dict[str, Any], original_message: dict[str, Any], *, capture_ref: str
) -> dict[str, Any]:
    """Retain an original observable rationale/call pair before its external SDK result."""
    return _record(journal, "assistant_action", original_message, capture_ref)


def record_demonstration_result(
    journal: dict[str, Any], actual_message: dict[str, Any], *, capture_ref: str
) -> dict[str, Any]:
    """Record an externally supplied observation; this function neither executes nor verifies it."""
    return _record(journal, "tool_result", actual_message, capture_ref)


def record_demonstration_final(
    journal: dict[str, Any], original_message: dict[str, Any], *, capture_ref: str
) -> dict[str, Any]:
    """Retain the real ordinary final answer after the actual submit result."""
    return _record(journal, "assistant_final", original_message, capture_ref)


def prepare_demonstration_review(journal: dict[str, Any]) -> dict[str, Any]:
    """Prepare message-level review inputs, never an admitted or tokenized SFT export."""
    view = demonstration_view(journal)
    if not view.finished:
        raise ValueError("Incomplete or unanswered demonstrations cannot prepare review targets")
    return {
        "schema_version": "codex_observable_review_candidate_v1",
        "journal_sha256": _digest(journal),
        "task_id": journal["task_id"],
        "rationale_profile": RATIONALE_PROFILE,
        "messages": view.messages,
        "tools": deepcopy(journal["tools"]),
        "message_loss_mask": [int(message["role"] == "assistant") for message in view.messages],
        "accepted": False,
        "training_qualified": False,
        "sft_export_allowed": False,
        "later_promotion_allowed": False,
        "native_reasoning_quota_satisfied": False,
        "source_authenticated": False,
        "argument_schema_validated": False,
        "token_masks_measured": False,
        "student_budgets_measured": False,
        "provider_usage_measured": False,
        "required_external_checks": [
            "independent_capture_and_task_provenance",
            "teacher_terms_and_data_rights",
            "exact_sdk_argument_schema_and_action_replay",
            "double_native_verification",
            "gemma_encoding_token_masks_and_final_stop",
            "student_context_generation_tool_turn_and_runtime_budgets",
            "complete_provider_usage_and_runtime_accounting",
            "observable_rationale_profile_authorization_and_semantic_quality",
            "public_and_factual_grounding_and_leakage_review",
        ],
    }
