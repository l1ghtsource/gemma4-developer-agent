import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from jsonschema import Draft202012Validator, SchemaError, ValidationError, validators

from gemma4_agent.trajectories.agent import TOOLS
from gemma4_agent.trajectories.natural import normalize_response

type WireOperation = Literal["propose", "execute_proposal", "read_public_source"]

_SDK_VALIDATOR = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda _checker, value: type(value) is int
    ),
)


@dataclass(frozen=True)
class ActionWire:
    operation: WireOperation
    message: dict[str, Any]
    original_content: str


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Action wire repeats a decoded JSON key")
        result[key] = value
    return result


def _nonfinite(value: str) -> Any:
    raise ValueError("Action wire contains a non-finite JSON value: " + value)


def _finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite(item) for item in value)
    return True


def _object(text: str) -> dict[str, Any]:
    value = json.loads(text, object_pairs_hook=_unique, parse_constant=_nonfinite)
    if not isinstance(value, dict) or not _finite(value):
        raise ValueError("Action wire requires a finite JSON object")
    return value


def _sdk_schema(value: Any) -> Any:
    if isinstance(value, list):
        return [_sdk_schema(item) for item in value]
    if not isinstance(value, dict):
        return deepcopy(value)
    if any(key in value for key in ["$ref", "$dynamicRef", "$recursiveRef"]):
        raise ValueError("Action wire supports only inline original SDK schemas")
    nullable = value.get("nullable", False)
    if type(nullable) is not bool:
        raise ValueError("Original SDK nullable flag is not boolean")
    result = {key: _sdk_schema(item) for key, item in value.items() if key != "nullable"}
    if result.get("type") == "object":
        result.setdefault("additionalProperties", False)
    # SDK declarations use OpenAPI nullable; the private JSON wire uses JSON Schema.
    return {"anyOf": [result, {"type": "null"}]} if nullable else result


def sdk_argument_schema(tools: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Compile a private inline argument schema without changing SDK declarations."""
    if name not in TOOLS:
        raise ValueError("Action wire names an unknown original SDK function")
    matches = [tool for tool in tools if tool.get("function", {}).get("name") == name]
    if len(matches) != 1 or matches[0].get("type") != "function":
        raise ValueError("Action wire has no unique original SDK function")
    original = matches[0]["function"].get("parameters")
    if not isinstance(original, dict) or original.get("type") != "object":
        raise ValueError("Action wire requires an original SDK argument object schema")
    schema = _sdk_schema(original)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError("Action wire original SDK schema is invalid") from exc
    return schema


def _validate_arguments(tools: list[dict[str, Any]], name: str, arguments: Any) -> None:
    if not isinstance(arguments, dict) or not _finite(arguments):
        raise ValueError("Action wire arguments must be a finite object")
    if len(json.dumps(arguments, ensure_ascii=False).encode()) > 32768:
        raise ValueError("Action wire argument object exceeds its byte ceiling")
    try:
        _SDK_VALIDATOR(sdk_argument_schema(tools, name)).validate(arguments)
    except ValidationError as exc:
        raise ValueError("Action wire arguments do not satisfy the original SDK profile") from exc


def _frame_schema(
    name: str, arguments: dict[str, Any], operation: str | None = None
) -> dict[str, Any]:
    properties: dict[str, Any] = {"function": {"const": name}, "arguments": arguments}
    if operation is not None:
        properties = {"operation": {"const": operation}, **properties}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def action_wire_schema(
    tools: list[dict[str, Any]], *, proposal: dict[str, str] | None = None
) -> dict[str, Any]:
    """Describe one guide call or one explicit actor execution/public-read choice."""
    if proposal is None:
        names = [tool.get("function", {}).get("name") for tool in tools]
        if not names or not all(isinstance(n, str) for n in names) or len(names) != len(set(names)):
            raise ValueError("Guide JSON wire requires unique SDK names")
        return {"oneOf": [_frame_schema(name, sdk_argument_schema(tools, name)) for name in names]}
    arguments = _object(proposal["arguments"])
    _validate_arguments(tools, proposal["name"], arguments)
    return {
        "oneOf": [
            _frame_schema(
                proposal["name"],
                {
                    "type": "object",
                    "properties": {key: {"const": value} for key, value in arguments.items()},
                    "required": list(arguments),
                    "additionalProperties": False,
                },
                "execute_proposal",
            ),
            _frame_schema(
                "read_file", sdk_argument_schema(tools, "read_file"), "read_public_source"
            ),
        ]
    }


def action_wire_response_format(
    tools: list[dict[str, Any]], *, proposal: dict[str, str] | None = None
) -> dict[str, Any]:
    """Use an explicit JSON response schema, without claiming native XML tool constraints."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "guide_action" if proposal is None else "actor_action_or_public_read",
            "strict": True,
            "schema": action_wire_schema(tools, proposal=proposal),
        },
    }


def parse_action_wire(
    response: dict[str, Any],
    tools: list[dict[str, Any]],
    *,
    actor: bool,
) -> ActionWire:
    """Parse actual structural content; retain native reasoning and never execute a guide."""
    choices = response.get("choices")
    if (
        not isinstance(choices, list)
        or len(choices) != 1
        or not isinstance(choices[0], dict)
        or choices[0].get("finish_reason") != "stop"
    ):
        raise ValueError("Action wire response is missing, truncated or has the wrong finish")
    raw = choices[0].get("message")
    identity = response.get("id")
    if (
        not isinstance(raw, dict)
        or raw.get("role") != "assistant"
        or raw.get("tool_calls")
        or raw.get("function_call")
        or not isinstance(identity, str)
        or not identity
    ):
        raise ValueError(
            "Action wire requires one identified assistant response without native calls"
        )
    content = raw.get("content")
    native_fields = [raw.get(name) for name in ["reasoning", "reasoning_content"]]
    if any(value is not None and not isinstance(value, str) for value in native_fields) or (
        all(native_fields) and native_fields[0] != native_fields[1]
    ):
        raise ValueError("Action wire has ambiguous or non-string native reasoning fields")
    if not isinstance(content, str) or len(content.encode()) > 65536:
        raise ValueError("Action wire content is not one bounded structural JSON string")
    frame = _object(content)
    fields = {"operation", "function", "arguments"} if actor else {"function", "arguments"}
    if set(frame) != fields or not isinstance(frame["function"], str):
        raise ValueError("Action wire has missing, extra or invalid framing fields")
    operation: WireOperation = "propose"
    if actor:
        if not isinstance(frame["operation"], str) or frame["operation"] not in {
            "execute_proposal",
            "read_public_source",
        }:
            raise ValueError("Actor JSON wire has an unknown operation")
        operation = frame["operation"]
        if operation == "read_public_source" and frame["function"] != "read_file":
            raise ValueError("Public-read deferral supports only the original read_file SDK call")
    _validate_arguments(tools, frame["function"], frame["arguments"])
    function = {
        "name": frame["function"],
        "arguments": json.dumps(frame["arguments"], ensure_ascii=False),
    }
    converted = deepcopy(response)
    # This body is call framing, never ordinary actor prose or a source of thinking.
    converted["choices"][0]["message"]["content"] = ""
    converted["choices"][0]["message"]["tool_calls"] = [
        {
            "id": "json-action-" + hashlib.sha256(identity.encode()).hexdigest()[:24],
            "type": "function",
            "function": function,
        }
    ]
    message = normalize_response(
        converted,
        {tool["function"]["name"] for tool in tools},
        final=False,
        minimum_reasoning=0,
    )
    return ActionWire(operation, message, content)


def require_actor_wire_choice(parsed: ActionWire, proposal: dict[str, str] | None) -> None:
    """Allow a real additional public read or an exact actor-emitted proposal execution."""
    if proposal is None:
        raise ValueError("Actor choice lacks its one current private proposal")
    actual = parsed.message["tool_calls"][0]["function"]
    if parsed.operation == "read_public_source":
        if actual["name"] != "read_file":
            raise ValueError("Public-read branch changed its original SDK function")
        return
    if parsed.operation != "execute_proposal":
        raise ValueError("Actor execution lacks its one current private proposal")
    if actual["name"] != proposal["name"] or json.dumps(
        _object(actual["arguments"]), sort_keys=True, allow_nan=False
    ) != json.dumps(_object(proposal["arguments"]), sort_keys=True, allow_nan=False):
        raise ValueError("JSON actor action differs from the current proposal")
