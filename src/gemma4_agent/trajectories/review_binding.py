import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from gemma4_agent.trajectories.alignment import AlignmentDecision
from gemma4_agent.trajectories.contracts import CollectionConfig, CompactPlan, write_json
from gemma4_agent.trajectories.evidence_compression import (
    EvidenceTraceVerdict,
    ReviewBindingError,
    require_semantic_evidence,
)
from gemma4_agent.trajectories.provider import structured_call


def require_no_declared_rejection(answer: str) -> None:
    """Preserve a root rejection even when a later citation or JSON tail is malformed."""
    decoder = json.JSONDecoder()
    text = answer.lstrip()
    if not text.startswith("{"):
        return
    index = 1
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        try:
            key, index = decoder.raw_decode(text, index)
            if not isinstance(key, str):
                return
            while index < len(text) and text[index].isspace():
                index += 1
            if index >= len(text) or text[index] != ":":
                return
            index += 1
            while index < len(text) and text[index].isspace():
                index += 1
            value, index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            return
        if (
            (key == "decision" and value == "reject")
            or (
                key
                in {
                    "evidence_grounded",
                    "preserves_requirements",
                    "no_privileged_hindsight",
                    "checks_meaningful",
                }
                and value is False
            )
            or (key == "problems" and isinstance(value, list) and bool(value))
        ):
            raise ValueError(
                "Semantic SFT review rejected replay: actual provider answer declares " + key
            )
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text) or text[index] != ",":
            return
        index += 1


def repair_review_request(
    original: list[dict[str, str]], answer: str, kind: str, error: str
) -> list[dict[str, str]]:
    """Keep all public evidence unchanged and address a mechanical error to its reviewer."""
    request = deepcopy(original)
    payload = json.loads(request[-1]["content"])
    payload["binding_repair_feedback"] = {
        "previous_provider_answer": answer,
        "validation_error_kind": kind,
        "validation_error": error,
        "instruction": "Correct only schema, requirement identity or citations against the unchanged original issue and actual replay. Do not change actions, tool outputs, assertions, inputs or expected behavior. A literal reported wrong value must come from the issue; use an empty value when none was given. If no genuine post-edit evidence supports a requirement, reject it. Never change a substantive rejection merely to obtain acceptance. Hidden verification data remains unavailable.",
    }
    request[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    return request


def validate_review_binding(
    config: CollectionConfig,
    answer: str,
    alignment: AlignmentDecision,
    plan: CompactPlan,
    messages: list[dict[str, Any]],
    issue: str,
) -> EvidenceTraceVerdict:
    require_no_declared_rejection(answer)
    verdict = EvidenceTraceVerdict.model_validate_json(answer)
    require_semantic_evidence(
        verdict,
        alignment,
        plan,
        messages,
        issue,
        normalize_quote_typography=config.review_quote_typography_normalization,
        normalize_quote_layout=config.review_quote_layout_normalization,
        observation_line_index=config.review_observation_line_index,
        exact_requirement_quote=config.review_quote_encoding == "schema_enum",
        distinguish_binding_errors=True,
        issue_authority=config.review_issue_authority,
    )
    return verdict


def binding_error_details(error: ReviewBindingError | ValidationError) -> dict[str, str]:
    return {
        "error_kind": error.kind if isinstance(error, ReviewBindingError) else "schema",
        "error": str(error),
    }


def check_review_evidence(
    config: CollectionConfig,
    request: list[dict[str, str]],
    alignment: AlignmentDecision,
    plan: CompactPlan,
    messages: list[dict[str, Any]],
    issue: str,
) -> None:
    payload = json.loads(request[-1]["content"])
    actual = [json.loads(row["content"]) for row in messages if row.get("role") == "tool"]
    supplied = [
        json.loads(row["content"])
        for row in payload["executed_student_messages"]
        if row.get("role") == "tool"
    ]
    if (
        payload["original_issue"] != issue
        or payload["requirements"] != [row.model_dump() for row in alignment.requirements]
        or payload["preservation_map"]["steps"] != [row.model_dump() for row in plan.steps]
        or payload["preservation_map"]["final"] != plan.final
        or payload["output_schema"] != EvidenceTraceVerdict.model_json_schema()
        or supplied != actual
        or "binding_repair_feedback" in payload
        or bool(payload.get("original_issue_is_authoritative")) != config.review_issue_authority
    ):
        raise ValueError(
            "Review request differs from the original issue, plan or actual observations"
        )


async def review_with_binding_repair(
    config: CollectionConfig,
    directory: Path,
    original_request: list[dict[str, str]],
    alignment: AlignmentDecision,
    plan: CompactPlan,
    messages: list[dict[str, Any]],
    issue: str,
) -> EvidenceTraceVerdict:
    """Repair only binding/JSON failures; never retry a substantive semantic rejection."""
    if not config.review_requirement_evidence or config.review_binding_attempts < 2:
        raise ValueError("Binding repair requires its registered evidence/attempt profile")
    check_review_evidence(config, original_request, alignment, plan, messages, issue)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "binding-attempts.json").exists():
        raise ValueError("Binding review already ran; preserve its original responses")
    write_json(directory / "original_request.json", original_request)
    metadata: dict[str, Any] = {
        "schema": "semantic_binding_repair_v1",
        "max_attempts": config.review_binding_attempts,
        "selected_attempt": None,
        "attempts": [],
    }
    request = original_request
    for index in range(config.review_binding_attempts):
        stage = directory / f"attempt-{index}"
        row: dict[str, Any] = {"attempt": index}
        metadata["attempts"].append(row)
        write_json(directory / "binding-attempts.json", metadata)
        try:
            answer, _ = await structured_call(config, stage, request)
        except Exception as error:
            row.update(status="provider_error", error=type(error).__name__ + ": " + str(error))
            write_json(directory / "binding-attempts.json", metadata)
            raise
        try:
            require_no_declared_rejection(answer)
            parsed = EvidenceTraceVerdict.model_validate_json(answer)
            write_json(stage / "result.json", parsed.model_dump())
            verdict = validate_review_binding(config, answer, alignment, plan, messages, issue)
        except (ReviewBindingError, ValidationError) as error:
            details = binding_error_details(error)
            row.update(status="binding_error", **details)
            write_json(stage / "validation.json", {"accepted": False, **details})
            write_json(directory / "binding-attempts.json", metadata)
            if index + 1 == config.review_binding_attempts:
                raise
            request = repair_review_request(
                original_request, answer, details["error_kind"], details["error"]
            )
        except ValueError as error:
            row.update(status="semantic_rejection", error=str(error))
            write_json(
                stage / "validation.json",
                {"accepted": False, "error": str(error), "error_kind": "semantic"},
            )
            write_json(directory / "binding-attempts.json", metadata)
            raise
        else:
            row["status"] = "accepted"
            metadata["selected_attempt"] = index
            write_json(stage / "validation.json", {"accepted": True})
            write_json(directory / "result.json", verdict.model_dump())
            write_json(directory / "binding-attempts.json", metadata)
            return verdict
    raise ValueError("Binding review ended without an accepted verdict")


def audit_binding_review(
    config: CollectionConfig,
    directory: Path,
    original_request: list[dict[str, str]],
    alignment: AlignmentDecision,
    plan: CompactPlan,
    messages: list[dict[str, Any]],
    issue: str,
) -> EvidenceTraceVerdict:
    """Recompute every failed citation and repair input, rejecting semantic-rejection retries."""
    from gemma4_agent.trajectories.audit import check_provider_lineage
    from gemma4_agent.trajectories.structured import (
        check_structured_answer_lineage,
        check_structured_request,
    )

    check_review_evidence(config, original_request, alignment, plan, messages, issue)
    if json.loads((directory / "original_request.json").read_text()) != original_request:
        raise ValueError("Binding review saw changed original evidence")
    metadata = json.loads((directory / "binding-attempts.json").read_text())
    rows = metadata["attempts"]
    if (
        metadata["schema"] != "semantic_binding_repair_v1"
        or metadata["max_attempts"] != config.review_binding_attempts
        or not 1 <= len(rows) <= config.review_binding_attempts
        or metadata["selected_attempt"] != len(rows) - 1
        or [row["attempt"] for row in rows] != list(range(len(rows)))
        or sorted(p.name for p in directory.glob("attempt-*"))
        != [f"attempt-{i}" for i in range(len(rows))]
    ):
        raise ValueError("Binding review attempt lineage is incomplete or changed")
    request = original_request
    verdict = None
    for index, row in enumerate(rows):
        stage = directory / f"attempt-{index}"
        if json.loads((stage / "effective_request.json").read_text()) != request:
            raise ValueError("Binding repair omitted evidence or changed its actual feedback")
        check_structured_request(stage, config)
        check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
        check_structured_answer_lineage(stage)
        answer = (stage / "answer.txt").read_bytes().decode("utf-8")
        try:
            require_no_declared_rejection(answer)
            parsed = EvidenceTraceVerdict.model_validate_json(answer)
            if json.loads((stage / "result.json").read_text()) != parsed.model_dump():
                raise ValueError("Binding verdict differs from its actual provider answer")
            verdict = validate_review_binding(config, answer, alignment, plan, messages, issue)
        except (ReviewBindingError, ValidationError) as error:
            details = binding_error_details(error)
            if index + 1 == len(rows) or row != {
                "attempt": index,
                "status": "binding_error",
                **details,
            }:
                raise ValueError(
                    "An unqualified binding verdict was selected or its error changed"
                ) from error
            if json.loads((stage / "validation.json").read_text()) != {
                "accepted": False,
                **details,
            }:
                raise ValueError("Saved binding validation differs from actual evidence") from error
            request = repair_review_request(
                original_request, answer, details["error_kind"], details["error"]
            )
        else:
            if index + 1 != len(rows) or row != {"attempt": index, "status": "accepted"}:
                raise ValueError("Review continued after acceptance or selected an earlier verdict")
            if json.loads((stage / "validation.json").read_text()) != {"accepted": True}:
                raise ValueError("Accepted binding validation changed")
    if (
        verdict is None
        or json.loads((directory / "result.json").read_text()) != verdict.model_dump()
    ):
        raise ValueError("Final binding review differs from its qualified provider verdict")
    return verdict
