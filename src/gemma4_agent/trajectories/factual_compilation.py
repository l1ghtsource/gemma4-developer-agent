import json
from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import Field

from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord
from gemma4_agent.trajectories.factual import (
    FactualClaim,
    FactualInventory,
    SupportedPublicFact,
    indexed_assertions,
)
from gemma4_agent.trajectories.structured import parse_stage_record, stage_response_format


class CompiledProbe(StrictRecord):
    claim_source_id: str
    disposition: Literal["probe"]
    claims: list[FactualClaim] = Field(min_length=1, max_length=8)
    fact: SupportedPublicFact | None = None


class CompiledSupport(StrictRecord):
    claim_source_id: str
    disposition: Literal["supported_nonprobeable"]
    fact: SupportedPublicFact


class CompiledRefusal(StrictRecord):
    claim_source_id: str
    disposition: Literal["unsupported", "nonfactual"]


class FactualCompilation(StrictRecord):
    compiled_assertions: list[
        Annotated[
            CompiledProbe | CompiledSupport | CompiledRefusal,
            Field(discriminator="disposition"),
        ]
    ] = Field(max_length=256)
    extraction_notes: str = Field(max_length=2400)


class CompiledFactualInventory(FactualInventory):
    claims: list[FactualClaim] = Field(max_length=256 * 8)
    unsupported_claim_ids: list[str] = Field(default_factory=list, max_length=256)
    supported_nonprobeable: list[SupportedPublicFact] = Field(default_factory=list, max_length=256)


def complete_compilation_request(
    config: CollectionConfig,
    request: list[dict[str, str]],
    scope_plan: dict[str, Any] | None = None,
    required_factual_ids: list[str] | None = None,
) -> list[dict[str, str]]:
    """Describe the output shape without copying the expanded decoder grammar into context."""
    if config.structured_output != "json_schema":
        raise ValueError("Complete factual compilation requires the bound JSON schema profile")
    result = deepcopy(request)
    payload = json.loads(result[-1]["content"])
    if len(payload["indexed_assertions"]) > 256:
        raise ValueError("Complete factual compilation exceeds the fragment limit")
    payload["output_schema"] = FactualCompilation.model_json_schema()
    payload["complete_assertion_compilation"] = True
    payload["explicit_exit_result_binding"] = True
    if required_factual_ids is not None:
        original_ids = [row["source_id"] for row in payload["indexed_assertions"]]
        if required_factual_ids != [i for i in original_ids if i in required_factual_ids]:
            raise ValueError("Required compiler dispositions differ from original fragment order")
        payload["required_factual_disposition_ids"] = list(required_factual_ids)
    if scope_plan is not None:
        from gemma4_agent.trajectories.assertion_scope import AssertionScopePlan

        plan = AssertionScopePlan.model_validate(scope_plan)
        if [row.claim_source_id for row in plan.questions] != [
            row["source_id"] for row in payload["indexed_assertions"]
        ]:
            raise ValueError("Compiler scope questions differ from its original fragments")
        payload["independent_scope_questions"] = plan.model_dump()
    payload["compilation_scope"] = (
        "Return exactly one ordered disposition per indexed original fragment. Put its complete "
        "probe or evidence/derivation inside that same entry. Unsupported and nonfactual are "
        "separate dispositions; do not classify intentions or questions as observed facts. "
        "An entry is metadata, not proof of every clause. Independent semantic vetoes remain."
        " For required_factual_disposition_ids choose a factual probe/support representation or "
        "an explicit unsupported refusal if you disagree; do not silently call those fragments "
        "nonfactual. This decoder coverage requirement supplies no observations or truth proof."
    )
    result[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    return result


def complete_compilation_schema(
    config: CollectionConfig, request: list[dict[str, str]]
) -> dict[str, Any]:
    """Bind decoder positions and bodies using the existing original-value constraints."""
    legacy = deepcopy(request)
    payload = json.loads(legacy[-1]["content"])
    assertions = payload["indexed_assertions"]
    if len(assertions) > 256:
        raise ValueError("Complete factual compilation exceeds the fragment limit")
    payload.pop("complete_assertion_compilation")
    payload["output_schema"] = FactualInventory.model_json_schema()
    legacy[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    schema = stage_response_format(config, legacy)["json_schema"]["schema"]
    properties = schema["properties"]
    probes = (
        properties["claims"].get("items", {}).get("anyOf", [])
        if properties["claims"].get("maxItems") != 0
        else []
    )
    supported = (
        properties["supported_nonprobeable"].get("items", {}).get("anyOf", [])
        if properties["supported_nonprobeable"].get("maxItems") != 0
        else []
    )
    positions = []
    for assertion in assertions:
        identifier = assertion["source_id"]
        variants = []
        for disposition in ["unsupported", "nonfactual", "probe", "supported_nonprobeable"]:
            if disposition == "nonfactual" and identifier in payload.get(
                "required_factual_disposition_ids", []
            ):
                continue
            body = {
                "claim_source_id": {"type": "string", "const": identifier},
                "disposition": {"type": "string", "const": disposition},
            }
            if disposition in {"probe", "supported_nonprobeable"}:
                options = probes if disposition == "probe" else supported
                matches = [
                    item
                    for item in options
                    if item["properties"]["claim_source_id"]["const"] == identifier
                ]
                if not matches:
                    continue
                body["claims" if disposition == "probe" else "fact"] = (
                    {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8,
                        "items": {"anyOf": matches},
                    }
                    if disposition == "probe"
                    else {"anyOf": matches}
                )
                if disposition == "probe":
                    body["fact"] = {
                        "anyOf": [
                            {"type": "null"},
                            *[
                                item
                                for item in supported
                                if item["properties"]["claim_source_id"]["const"] == identifier
                            ],
                        ]
                    }
            variants.append(
                {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": body,
                    "required": list(body),
                }
            )
        positions.append({"anyOf": variants})
    entries: dict[str, Any] = {
        "type": "array",
        "minItems": len(positions),
        "maxItems": len(positions),
        "items": False,
    }
    if positions:
        entries["prefixItems"] = positions
    return {
        "title": "CompleteFactualCompilation",
        "type": "object",
        "additionalProperties": False,
        "$defs": schema["$defs"],
        "properties": {
            "compiled_assertions": entries,
            "extraction_notes": properties["extraction_notes"],
        },
        "required": ["compiled_assertions", "extraction_notes"],
    }


def parse_factual_inventory(
    text: str,
    messages: list[dict[str, Any]],
    *,
    message_index: int | None,
    complete_compilation: bool,
) -> FactualInventory:
    """Project actual structured metadata without rewriting any provider or assistant bytes."""
    if not complete_compilation:
        return parse_stage_record(FactualInventory, text)
    compiled = parse_stage_record(FactualCompilation, text)
    prefix = messages if message_index is None else messages[: message_index + 1]
    expected = [
        row
        for row in indexed_assertions(prefix)
        if message_index is None or row["message_index"] == message_index
    ]
    if [row.claim_source_id for row in compiled.compiled_assertions] != [
        row["source_id"] for row in expected
    ]:
        raise ValueError("Main compilation omitted, duplicated or reordered an original fragment")
    claims = []
    facts = []
    unsupported = []
    for row, assertion in zip(compiled.compiled_assertions, expected, strict=True):
        bodies = (
            [*row.claims, *([row.fact] if row.fact is not None else [])]
            if isinstance(row, CompiledProbe)
            else ([row.fact] if isinstance(row, CompiledSupport) else [])
        )
        for body in bodies:
            if (
                body.claim_source_id != row.claim_source_id
                or body.message_index != assertion["message_index"]
                or body.claim_quote
            ):
                raise ValueError("Compiled body differs from its original fragment identity")
            if isinstance(body, FactualClaim) and body.kind == "tool_exit":
                from gemma4_agent.trajectories.execution_facts import has_execution_identities

                if not body.execution_source_id and has_execution_identities(
                    messages[: body.message_index]
                ):
                    raise ValueError(
                        "Complete exit probe needs an explicitly selected command result"
                    )
        if isinstance(row, CompiledProbe):
            claims.extend(row.claims)
            if row.fact is not None:
                facts.append(row.fact)
        elif isinstance(row, CompiledSupport):
            facts.append(row.fact)
        elif row.disposition == "unsupported":
            unsupported.append(row.claim_source_id)
    return CompiledFactualInventory(
        claims=claims,
        supported_nonprobeable=facts,
        unsupported_claim_ids=unsupported,
        extraction_notes=compiled.extraction_notes,
    )
