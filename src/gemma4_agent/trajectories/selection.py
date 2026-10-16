import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import Field

from gemma4_agent.trajectories.contracts import StrictRecord, json_digest, write_json
from gemma4_agent.trajectories.evidence_compression import PrefixVerdict, require_prefix_acceptance
from gemma4_agent.trajectories.factual import FactualRejection
from gemma4_agent.trajectories.factual_compilation import parse_factual_inventory
from gemma4_agent.trajectories.factual_stage import (
    audit_factual_stage,
    audit_grounded_stage,
    call_factual_stage,
    call_grounded_stage,
    factual_stage_observations,
)
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.structured import parse_stage_record

if TYPE_CHECKING:
    from gemma4_agent.trajectories.contracts import CollectionConfig


class ResponseCandidate(StrictRecord):
    provider_index: int = Field(ge=0)
    response_sha256: str
    status: Literal["deterministic_reject", "critic_reject", "factual_reject", "selected"]
    error: str = ""


class ResponseSelection(StrictRecord):
    message_index: int = Field(ge=2)
    request_sha256: str
    candidates: list[ResponseCandidate] = Field(default_factory=list)
    selected_provider_index: int | None = None


async def select_public_response(
    config: "CollectionConfig",
    client: httpx.AsyncClient,
    capture: ProviderCapture,
    request: dict[str, Any],
    directory: Path,
    *,
    attempts: int,
    message_index: int,
    normalize: Callable[[dict[str, Any]], dict[str, Any]],
    validate: Callable[[dict[str, Any]], None],
    review_request: Callable[[dict[str, Any]], list[dict[str, str]]],
    factual_prefix: list[dict[str, Any]] | None = None,
    factual_issue: str = "",
    factual_policy: str = "",
    independent_evidence_brief: bool = False,
    independent_assertion_review: bool = False,
    independent_prefix_scope: bool = False,
) -> dict[str, Any]:
    """Select unchanged online text from identical public requests without critic feedback."""
    if not 2 <= attempts <= 4:
        raise ValueError("Public response selection needs two to four declared candidates")
    if factual_prefix is not None and (not factual_policy or len(factual_prefix) != message_index):
        raise ValueError("Online factual selection requires its exact prior prefix and policy")
    directory.mkdir(parents=True, exist_ok=False)
    frozen_request = json.loads(json.dumps(request))
    record = ResponseSelection(message_index=message_index, request_sha256=json_digest(request))
    for candidate_index in range(attempts):
        response = await client.post(config.endpoint + "/chat/completions", json=frozen_request)
        response.raise_for_status()
        if not capture.summary()["usage_complete"]:
            raise RuntimeError("Response selection has incomplete provider usage")
        raw = response.json()
        row = ResponseCandidate(
            provider_index=len(capture.calls) - 1,
            response_sha256=json_digest(raw),
            status="deterministic_reject",
        )
        record.candidates.append(row)
        try:
            message = normalize(raw)
            validate(message)
        except ValueError as exc:
            row.error = type(exc).__name__ + ": " + str(exc)
        else:
            if factual_prefix is not None:
                stage = directory / f"candidate-{candidate_index}" / "factual"
                messages = [*factual_prefix, message]
                text, usage = await call_factual_stage(
                    config,
                    factual_issue,
                    messages,
                    factual_policy,
                    stage,
                    message_index=message_index,
                    evidence_brief=independent_evidence_brief,
                    assertion_review=independent_assertion_review,
                )
                if not usage["usage_complete"]:
                    raise RuntimeError("Factual selection critic has incomplete usage")
                inventory = parse_factual_inventory(
                    text,
                    messages,
                    message_index=message_index,
                    complete_compilation=independent_assertion_review,
                )
                try:
                    factual_stage_observations(
                        inventory,
                        messages,
                        stage,
                        message_index=message_index,
                        assertion_review=independent_assertion_review,
                    )
                except FactualRejection as exc:
                    row.status = "factual_reject"
                    row.error = type(exc).__name__ + ": " + str(exc)
                    write_json(directory / "selection.json", record.model_dump())
                    continue
            stage = directory / f"candidate-{candidate_index}" / "review"
            text, usage = await call_grounded_stage(
                config,
                review_request(message),
                [*(factual_prefix or request["messages"]), message],
                stage,
                message_index=message_index,
                evidence_brief=independent_evidence_brief,
                prefix_scope=independent_prefix_scope,
            )
            if not usage["usage_complete"]:
                raise RuntimeError("Prefix selection critic has incomplete usage")
            # A format/transport failure aborts this attempt; it is not a semantic rejection.
            verdict = parse_stage_record(PrefixVerdict, text)
            try:
                require_prefix_acceptance(verdict)
            except ValueError as exc:
                row.status = "critic_reject"
                row.error = type(exc).__name__ + ": " + str(exc)
            else:
                row.status = "selected"
                record.selected_provider_index = row.provider_index
                write_json(directory / "selection.json", record.model_dump())
                return message
        write_json(directory / "selection.json", record.model_dump())
    raise ValueError("All declared public response candidates were rejected before execution")


def audit_response_selection(
    config: "CollectionConfig",
    directory: Path,
    request: dict[str, Any],
    calls: list[dict[str, Any]],
    selected_message: dict[str, Any] | None,
    *,
    attempts: int,
    message_index: int,
    normalize: Callable[[dict[str, Any]], dict[str, Any]],
    validate: Callable[[dict[str, Any]], None],
    review_request: Callable[[dict[str, Any]], list[dict[str, str]]],
    factual_prefix: list[dict[str, Any]] | None = None,
    factual_issue: str = "",
    factual_policy: str = "",
    independent_evidence_brief: bool = False,
    independent_assertion_review: bool = False,
    independent_prefix_scope: bool = False,
) -> list[int]:
    """Recompute every decision, including a fully rejected sequence with no executed action."""
    if factual_prefix is not None and (not factual_policy or len(factual_prefix) != message_index):
        raise ValueError("Factual selection audit requires its exact prior prefix and policy")
    record = ResponseSelection.model_validate_json((directory / "selection.json").read_text())
    outcome_valid = (
        record.selected_provider_index is None
        and len(record.candidates) == attempts
        and all(row.status != "selected" for row in record.candidates)
        if selected_message is None
        else bool(record.candidates)
        and record.selected_provider_index == record.candidates[-1].provider_index
        and record.candidates[-1].status == "selected"
        and all(row.status != "selected" for row in record.candidates[:-1])
    )
    if (
        record.message_index != message_index
        or record.request_sha256 != json_digest(request)
        or not 1 <= len(record.candidates) <= attempts
        or not outcome_valid
        or [row.provider_index for row in record.candidates]
        != list(
            range(record.candidates[0].provider_index, record.candidates[-1].provider_index + 1)
        )
    ):
        raise ValueError("Response selection differs from the registered boundary or candidate cap")
    indices = []
    for candidate_index, row in enumerate(record.candidates):
        indices.append(row.provider_index)
        if row.provider_index >= len(calls):
            raise ValueError("Selection cites an unavailable provider response")
        call = calls[row.provider_index]
        if call["request"] != request or json_digest(call["response"]) != row.response_sha256:
            raise ValueError("Candidate saw changed context or differs from actual provider bytes")
        try:
            message = normalize(call["response"])
            validate(message)
        except ValueError as exc:
            if row.status != "deterministic_reject" or row.error != (
                type(exc).__name__ + ": " + str(exc)
            ):
                raise ValueError("Stored deterministic rejection cannot be reproduced") from exc
            continue
        if row.status == "deterministic_reject":
            raise ValueError("A valid candidate was relabeled as a deterministic rejection")
        if factual_prefix is not None:
            stage = directory / f"candidate-{candidate_index}" / "factual"
            messages = [*factual_prefix, message]
            inventory = audit_factual_stage(
                config,
                factual_issue,
                messages,
                factual_policy,
                stage,
                message_index=message_index,
                evidence_brief=independent_evidence_brief,
                assertion_review=independent_assertion_review,
            )
            try:
                factual_stage_observations(
                    inventory,
                    messages,
                    stage,
                    message_index=message_index,
                    assertion_review=independent_assertion_review,
                )
            except FactualRejection as exc:
                if row.status != "factual_reject" or row.error != type(exc).__name__ + ": " + str(
                    exc
                ):
                    raise ValueError("Stored factual rejection cannot be reproduced") from exc
                continue
        if row.status == "factual_reject":
            raise ValueError("An accepting factual verdict was relabeled as a refusal")
        stage = directory / f"candidate-{candidate_index}" / "review"
        expected = review_request(message)
        text = audit_grounded_stage(
            config,
            expected,
            [*(factual_prefix or request["messages"]), message],
            stage,
            message_index=message_index,
            evidence_brief=independent_evidence_brief,
            prefix_scope=independent_prefix_scope,
        )
        verdict = parse_stage_record(PrefixVerdict, text)
        try:
            require_prefix_acceptance(verdict)
        except ValueError as exc:
            if row.status != "critic_reject" or row.error != type(exc).__name__ + ": " + str(exc):
                raise ValueError("Stored critic rejection cannot be reproduced") from exc
        else:
            if row.status != "selected" or row.error or message != selected_message:
                raise ValueError("Selection rewrote a response or discarded an accepting verdict")
    return indices
