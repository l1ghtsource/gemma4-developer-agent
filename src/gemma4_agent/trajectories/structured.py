import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from unidiff import PatchSet

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.factual_schema import bind_probe_sources, bound_fact_evidence


def parse_stage_record[T: BaseModel](model: type[T], text: str) -> T:
    """Validate unchanged model values, allowing literal control characters inside JSON strings."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        if not exc.msg.startswith("Invalid control character"):
            raise
        value = json.loads(text, strict=False)
    return model.model_validate(value)


def stage_response_format(
    config: CollectionConfig, messages: list[dict[str, str]]
) -> dict[str, Any]:
    """Constrain stage JSON to the actual schema and source ranges without changing evidence."""
    if config.structured_output == "json_object":
        return {"type": "json_object"}
    payload = json.loads(messages[-1]["content"])
    if payload.get("complete_assertion_compilation"):
        from gemma4_agent.trajectories.factual_compilation import complete_compilation_schema

        schema = complete_compilation_schema(config, messages)
    else:
        schema = deepcopy(payload["output_schema"])
    definitions = schema.get("$defs", {})
    for scope_key, question_model in [
        ("scope_assertions", "AssertionScopeQuestion"),
        ("prefix_scope_assertions", "PrefixScopeQuestion"),
    ]:
        if scope_key not in payload:
            continue
        questions = schema["properties"]["questions"]
        if len(payload[scope_key]) > questions["maxItems"]:
            raise ValueError("Assertion scope exceeds the declared planning schema limit")
        questions["minItems"] = questions["maxItems"] = len(payload[scope_key])
        positions = []
        for assertion in payload[scope_key]:
            variant = deepcopy(definitions[question_model])
            variant["properties"]["claim_source_id"] = {
                "type": "string",
                "const": assertion["source_id"],
            }
            positions.append(variant)
        if positions:
            questions["prefixItems"] = positions
        questions["items"] = False
    if "brief_sources" in payload:
        definitions["PublicFactQuote"] = bound_fact_evidence(
            definitions["PublicFactQuote"], payload["brief_sources"]
        )
    if "evidence_sources" in payload and "assertions" in payload:
        from gemma4_agent.trajectories.assertion_language import literal_navigation_hypothesis

        assessment_limit = schema["properties"]["assessments"].get("maxItems")
        if assessment_limit is not None and len(payload["assertions"]) > assessment_limit:
            raise ValueError("Assertion scope exceeds the declared assessment schema limit")
        definitions["PublicFactQuote"] = bound_fact_evidence(
            definitions["PublicFactQuote"], payload["evidence_sources"]
        )
        variants = []
        for assertion in payload["assertions"]:
            statuses = (
                ["nonfactual"]
                if literal_navigation_hypothesis(assertion["text"])
                else ["supported", "contradicted", "unestablished", "nonfactual"]
            )
            for status in statuses:
                variant = deepcopy(definitions["AssertionAssessment"])
                variant["properties"]["claim_source_id"] = {
                    "type": "string",
                    "const": assertion["source_id"],
                }
                variant["properties"]["status"] = {"type": "string", "const": status}
                variant["properties"]["evidence"]["minItems"] = int(
                    status in {"supported", "contradicted"}
                )
                variants.append(variant)
        assessments = schema["properties"]["assessments"]
        assessments["minItems"] = assessments["maxItems"] = len(payload["assertions"])
        if variants:
            assessments["prefixItems"] = [
                {
                    "anyOf": [
                        variant
                        for variant in variants
                        if variant["properties"]["claim_source_id"]["const"] == row["source_id"]
                    ]
                }
                for row in payload["assertions"]
            ]
            assessments["items"] = False
    if (
        "FactualClaim" in definitions
        and "public_trajectory" in payload
        and not payload.get("complete_assertion_compilation")
    ):
        from gemma4_agent.trajectories.factual import (
            asserted_exit_codes,
            assertion_probe_kinds,
            possible_probe_kinds,
            probe_quote_options,
        )

        properties = definitions["FactualClaim"]["properties"]
        kinds = possible_probe_kinds(payload["public_trajectory"])
        if kinds:
            properties["kind"]["enum"] = kinds
        else:
            schema["properties"]["claims"]["maxItems"] = 0
        properties["message_index"]["enum"] = [
            message["message_index"]
            for message in payload["public_trajectory"]
            if message["role"] == "assistant"
        ]
        properties["evidence_indices"]["items"]["enum"] = [
            message["message_index"]
            for message in payload["public_trajectory"]
            if message["role"] in {"user", "tool"}
        ]
        if "SupportedPublicFact" in definitions:
            definitions["SupportedPublicFact"]["properties"]["message_index"]["enum"] = properties[
                "message_index"
            ]["enum"]
            sources = payload["indexed_public_evidence"]
            definitions["PublicFactQuote"] = bound_fact_evidence(
                definitions["PublicFactQuote"], sources
            )
        variants = []
        for (index, kind), quotes in probe_quote_options(payload["public_trajectory"]).items():
            variant = deepcopy(definitions["FactualClaim"])
            fields = variant["properties"]
            fields["message_index"] = {"type": "integer", "const": index}
            fields["kind"] = {"type": "string", "const": kind}
            fields["claim_quote"] = {"type": "string", "enum": quotes}
            if kind == "pytest_summary":
                fields["expected_test_counts"]["minProperties"] = 1
            elif kind == "tool_exit":
                fields["expected_exit_code"] = {"type": "integer"}
                if codes := asserted_exit_codes("\n".join(quotes)):
                    fields["expected_exit_code"]["enum"] = codes
            elif kind == "same_failed_ids":
                fields["expected_failed_ids"]["minItems"] = 1
            variants.extend(
                bind_probe_sources(
                    variant,
                    payload["indexed_python_headers"],
                    payload["public_trajectory"],
                    "\n".join(quotes),
                    payload.get("indexed_prefix_operations", []),
                    bind_exit_results=payload.get("explicit_exit_result_binding", False),
                )
            )
        if variants:
            schema["properties"]["claims"]["items"] = {"anyOf": variants}
        else:
            schema["properties"]["claims"]["maxItems"] = 0
        assertions = payload.get("indexed_assertions")
        if assertions is not None:
            identifiers = [row["source_id"] for row in assertions]
            schema["required"] = sorted(
                set(schema["required"]) | {"unsupported_claim_ids", "supported_nonprobeable"}
            )
            indexed_variants = []
            supported_variants = []
            for row in assertions:
                earlier = [
                    message
                    for message in payload["public_trajectory"]
                    if message["message_index"] < row["message_index"]
                ]
                for kind in assertion_probe_kinds(row["text"], earlier):
                    variant = deepcopy(definitions["FactualClaim"])
                    fields = variant["properties"]
                    fields["message_index"] = {"type": "integer", "const": row["message_index"]}
                    fields["kind"] = {"type": "string", "const": kind}
                    fields["claim_source_id"] = {"type": "string", "const": row["source_id"]}
                    fields["claim_quote"]["maxLength"] = 0
                    variant["required"] = sorted(set(variant["required"]) | {"claim_source_id"})
                    if kind == "pytest_summary":
                        fields["expected_test_counts"]["minProperties"] = 1
                    elif kind == "tool_exit":
                        fields["expected_exit_code"] = {"type": "integer"}
                        if codes := asserted_exit_codes(row["text"]):
                            fields["expected_exit_code"]["enum"] = codes
                    elif kind == "same_failed_ids":
                        fields["expected_failed_ids"]["minItems"] = 1
                    indexed_variants.extend(
                        bind_probe_sources(
                            variant,
                            payload["indexed_python_headers"],
                            payload["public_trajectory"],
                            row["text"],
                            payload.get("indexed_prefix_operations", []),
                            bind_exit_results=payload.get("explicit_exit_result_binding", False),
                        )
                    )
                variant = deepcopy(definitions["SupportedPublicFact"])
                fields = variant["properties"]
                fields["message_index"] = {"type": "integer", "const": row["message_index"]}
                fields["claim_source_id"] = {"type": "string", "const": row["source_id"]}
                fields["claim_quote"]["maxLength"] = 0
                variant["required"] = sorted(set(variant["required"]) | {"claim_source_id"})
                supported_variants.append(variant)
            if indexed_variants:
                schema["properties"]["claims"]["items"] = {"anyOf": indexed_variants}
                # Multiple headers can support one fragment. Bound repetition without
                # silently deduplicating or changing any raw compiler/provider answer.
                schema["properties"]["claims"]["maxItems"] = min(
                    128, max(8, 2 * len(indexed_variants))
                )
            else:
                schema["properties"]["claims"]["maxItems"] = 0
            if supported_variants:
                schema["properties"]["supported_nonprobeable"]["items"] = {
                    "anyOf": supported_variants
                }
                schema["properties"]["supported_nonprobeable"]["maxItems"] = min(
                    128, len(identifiers)
                )
            else:
                schema["properties"]["supported_nonprobeable"]["maxItems"] = 0
            schema["properties"]["unsupported_factual_quotes"]["maxItems"] = 0
            unsupported = schema["properties"]["unsupported_claim_ids"]
            unsupported["maxItems"] = min(128, len(identifiers))
            if identifiers:
                unsupported["items"]["enum"] = identifiers
    if "ObligationVerdict" in definitions and "actual_messages" in payload:
        props = definitions["ObligationVerdict"]["properties"]
        for name in ["issue_start_line", "issue_end_line"]:
            props[name]["maximum"] = len(payload["numbered_issue_lines"])
        indices = [
            row["message_index"] for row in payload["actual_messages"] if row["role"] == "tool"
        ]
        if indices:
            props["evidence_message_indices"]["items"]["enum"] = indices
        else:
            props["evidence_message_indices"]["maxItems"] = 0
    if "production_patch" in payload and "RequirementSelection" in definitions:
        paths = sorted(file.path for file in PatchSet(payload["production_patch"]))
        if not paths:
            raise ValueError("Eligibility schema requires nonempty production paths")
        properties = definitions["RequirementSelection"]["properties"]
        properties["patch_paths"]["items"] = {"type": "string", "enum": paths}
        source_lines = definitions["SourceLines"]
        properties["issue_lines"] = bounded_lines(
            source_lines, len(payload["original_issue"].splitlines())
        )
        rejection = definitions["RejectionSelection"]
        variants = []
        for source in ["original_issue", "production_patch"]:
            variant = deepcopy(rejection)
            variant["properties"]["source"] = {"type": "string", "const": source}
            variant["properties"]["source_lines"] = bounded_lines(
                source_lines, len(payload[source].splitlines())
            )
            variants.append(variant)
        definitions["RejectionSelection"] = {"anyOf": variants}
    if "RetainedAction" in definitions:
        ledger = payload["successful_rollout"]["executed_tools"]
        maximum = len(ledger) - 1
        if maximum < 0:
            raise ValueError("Compression schema requires a real nonempty ledger")
        for name in ["RetainedAction", "OmittedAction"]:
            definitions[name]["properties"]["source_index"]["maximum"] = maximum
        definitions["RetainedAction"]["properties"]["analysis"]["maxLength"] = 0
        schema["properties"]["final"]["maxLength"] = 0
        schema["properties"]["retained_actions"]["maxItems"] = min(
            config.student.tool_calls,
            config.student.turns - int(config.rationale_mode == "causal_reasoning"),
            60,
        )
        schema["properties"]["omissions"]["maxItems"] = len(ledger)
        coverage = definitions["SelectedCoverage"]["properties"]
        coverage["source_indices"]["items"]["maximum"] = maximum
        identifiers = [row["identifier"] for row in payload["requirements"]]
        if identifiers:
            coverage["identifier"] = {"type": "string", "enum": identifiers}
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.get("title", "trajectory_stage"), "schema": schema},
    }


def bounded_lines(schema: dict[str, Any], count: int) -> dict[str, Any]:
    """Limit citations to the actual immutable text; ordering still needs parser validation."""
    if count < 1:
        raise ValueError("Indexed citations require nonempty original source")
    bounded = deepcopy(schema)
    for key in ["first_line", "last_line"]:
        bounded["properties"][key]["maximum"] = count
    return bounded


def check_structured_request(directory: Path, config: CollectionConfig) -> None:
    """Recompute the exact wire schema from frozen config and effective stage evidence."""
    if config.teacher_protocol != "glm_vllm":
        from gemma4_agent.trajectories.teacher_protocol import require_teacher_options

        with gzip.open(directory / "requests.jsonl.gz", "rt") as stream:
            actual = [json.loads(line)["request"] for line in stream]
        if not actual:
            raise ValueError("DeepSeek stage has no actual captured request")
        for request in actual:
            require_teacher_options(config, request, config.planner_reasoning_effort)
            if request.get("max_tokens") != config.planner_output_tokens:
                raise ValueError("Actual DeepSeek stage completion ceiling changed")
    if config.structured_output != "json_schema":
        return
    messages = json.loads((directory / "effective_request.json").read_text())
    expected = stage_response_format(config, messages)
    with gzip.open(directory / "requests.jsonl.gz", "rt") as stream:
        requests = [json.loads(line)["request"] for line in stream]
    if not requests or any(
        row.get("messages") != messages or row.get("response_format") != expected
        for row in requests
    ):
        raise ValueError("Stage wire schema or effective messages differ from frozen inputs")
