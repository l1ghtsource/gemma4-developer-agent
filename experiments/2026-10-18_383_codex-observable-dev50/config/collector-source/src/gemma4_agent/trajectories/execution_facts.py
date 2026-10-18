import json
import re
from copy import deepcopy
from typing import Any

from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualRejection,
    asserted_exit_codes,
    assertion_quote,
    command_observation,
    fact_evidence_sources,
)


def asserted_exception_quotes(text: str) -> list[str]:
    """Select complete named exceptions with quoted messages from unchanged assertion text."""
    pattern = (
        r"\b[A-Za-z_]\w*(?:Error|Exception):[ \t]*"
        r"""(?:'(?:\\.|[^'\\\r\n])*'|"(?:\\.|[^"\\\r\n])*")"""
    )
    return list(dict.fromkeys(match[0] for match in re.finditer(pattern, text)))


def completed_command_sources(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain uniquely paired completed commands with typed stdout, stderr and status."""
    sources = []
    for source, _ in fact_evidence_sources(messages):
        if source["source_kind"] != "executed_argument":
            continue
        message = messages[source["message_index"]]
        if (
            sum(
                row["role"] == "tool" and row.get("tool_call_id") == source["tool_call_id"]
                for row in messages
            )
            != 1
        ):
            continue
        result = json.loads(message["content"])
        if not (
            (result.get("status") == "ok" and not result.get("error_type"))
            or (result.get("status") == "error" and result.get("error_type") == "CommandError")
            or ("status" not in result and "error_type" not in result)
        ):
            continue
        try:
            observed = command_observation(message)
        except ValueError:
            continue
        if (
            type(observed.get("exit_code")) is not int
            or not isinstance(observed.get("stdout"), str)
            or not isinstance(observed.get("stderr"), str)
        ):
            continue
        sources.append(source)
    return sources


def has_execution_identities(messages: list[dict[str, Any]]) -> bool:
    return any("tool_call_id" in row or row.get("tool_calls") for row in messages)


def bind_completed_result_sources(
    variant: dict[str, Any],
    messages: list[dict[str, Any]],
    assertion_text: str,
    *,
    bind_exit_results: bool = False,
) -> list[dict[str, Any]]:
    """Bind an original exception or exit value to one selected completed result."""
    fields = variant["properties"]
    kind = fields["kind"]["const"]
    quotes = (
        asserted_exception_quotes(assertion_text)
        if kind == "tool_exception"
        else [assertion_text]
        if bind_exit_results
        and kind == "tool_exit"
        and len(asserted_exit_codes(assertion_text)) == 1
        else []
    )
    if not quotes:
        selected = deepcopy(variant)
        selected["properties"]["execution_source_id"] = {"type": "string", "const": ""}
        return [selected]
    index = fields["message_index"]["const"]
    sources = completed_command_sources(messages[:index])
    if kind == "tool_exit" and not sources and not has_execution_identities(messages[:index]):
        # Preserve the existing flat-observation profile; it supplies no command identity.
        selected = deepcopy(variant)
        selected["properties"]["execution_source_id"] = {"type": "string", "const": ""}
        return [selected]
    evidence = [
        number for number, row in enumerate(messages[:index]) if row["role"] in {"user", "tool"}
    ]
    variants = []
    for source in sources:
        selected = deepcopy(variant)
        props = selected["properties"]
        props["source_quote"] = {"type": "string", "enum": quotes}
        props["execution_source_id"] = {"type": "string", "const": source["source_id"]}
        props["source_message_index"] = {"type": "integer", "const": source["message_index"]}
        props["evidence_indices"] = {"type": "array", "const": evidence}
        selected["required"] = sorted(
            set(selected["required"]) | {"execution_source_id", "source_message_index"}
        )
        variants.append(selected)
    return variants


def validate_exit_result(claim: FactualClaim, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare the asserted integer with only the selected tool's actual exit status."""
    original = assertion_quote(claim, messages)
    if (
        claim.kind != "tool_exit"
        or claim.source_quote != original
        or type(claim.expected_exit_code) is not int
        or asserted_exit_codes(original) != [claim.expected_exit_code]
    ):
        raise ValueError("Exit probe changed or omitted the original asserted integer")
    source, result = selected_completed_result(claim, messages)
    if result["exit_code"] != claim.expected_exit_code:
        raise FactualRejection("Asserted exit code contradicts the selected command result")
    return {
        "exit_code": result["exit_code"],
        "execution_source_id": source["source_id"],
        "source_message_index": source["message_index"],
        "tool_call_id": source["tool_call_id"],
        "scope": "Selected tool status only; not a pipeline component status, semantic command referent or revision identity",
    }


def selected_completed_result(
    claim: FactualClaim, messages: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    if claim.source_message_index not in claim.evidence_indices:
        raise ValueError("Selected command result is outside the declared earlier evidence")
    source = next(
        (
            row
            for row in completed_command_sources(messages[: claim.message_index])
            if row["source_id"] == claim.execution_source_id
        ),
        None,
    )
    if source is None or source["message_index"] != claim.source_message_index:
        raise ValueError("Probe needs one uniquely paired earlier command result")
    return source, command_observation(messages[source["message_index"]])


def validate_exception_result(
    claim: FactualClaim, messages: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compare the original asserted text with one explicitly bound completed result only."""
    if claim.kind != "tool_exception":
        raise ValueError("Explicit command-result binding requires a named-exception probe")
    if claim.source_quote not in asserted_exception_quotes(assertion_quote(claim, messages)):
        raise ValueError("Exception probe changed or truncated the original asserted exception")
    source, result = selected_completed_result(claim, messages)
    output = result["stdout"] + "\n" + result["stderr"]
    if claim.source_quote not in asserted_exception_quotes(output):
        raise FactualRejection("Asserted exception is absent from the selected command output")
    return {
        "observed_exception": claim.source_quote,
        "execution_source_id": source["source_id"],
        "source_message_index": source["message_index"],
        "tool_call_id": source["tool_call_id"],
        "scope": "Selected visible output text only; not shell failure, revision identity or every assertion clause",
    }
