import json
from pathlib import Path
from typing import Any

from pydantic import Field

from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord
from gemma4_agent.trajectories.factual import (
    FactualInventory,
    PublicFactQuote,
    factual_request,
    indexed_public_evidence,
    inventory_observations,
    selected_fact_quote,
)
from gemma4_agent.trajectories.factual_compilation import (
    complete_compilation_request,
    parse_factual_inventory,
)
from gemma4_agent.trajectories.provider import structured_call
from gemma4_agent.trajectories.structured import check_structured_request, parse_stage_record


class EvidenceNote(StrictRecord):
    evidence: list[PublicFactQuote] = Field(min_length=1, max_length=8)
    description: str = Field(min_length=8, max_length=800)


class CausalEvidenceBrief(StrictRecord):
    notes: list[EvidenceNote] = Field(max_length=24)
    limitations: str = Field(max_length=1200)


def evidence_brief_request(
    messages: list[dict[str, Any]], message_index: int | None
) -> list[dict[str, str]]:
    """Describe earlier observations without the response, its verdict or prior reasoning."""
    if (
        message_index is None
        or not 2 <= message_index < len(messages)
        or messages[message_index]["role"] != "assistant"
    ):
        raise ValueError("Evidence brief requires one actual causal response boundary")
    return [
        {
            "role": "system",
            "content": (Path(__file__).parent / "prompts/natural_evidence_brief.md").read_text(),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "brief_sources": [
                        row
                        for row in indexed_public_evidence(messages[:message_index])
                        if row["role"] in {"user", "tool"}
                    ],
                    "scope": "Earlier original user/tool observations and matched executed arguments only. No assistant assertions, pending action, future observation or verdict is supplied.",
                    "output_schema": CausalEvidenceBrief.model_json_schema(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def validate_evidence_brief(
    brief: CausalEvidenceBrief, messages: list[dict[str, Any]], message_index: int | None
) -> None:
    """Bind fallible critic notes to actual earlier sources, never new solver observations."""
    sources = {
        row["source_id"]: row
        for row in json.loads(evidence_brief_request(messages, message_index)[1]["content"])[
            "brief_sources"
        ]
    }
    for note in brief.notes:
        for quote in note.evidence:
            if quote.source_id not in sources or not selected_fact_quote(quote, messages).strip():
                raise ValueError("Evidence brief cites unavailable or empty earlier source")
            source = sources[quote.source_id]
            if source["source_kind"] == "executed_argument":
                result = quote.executed_result
                paired = sources.get(result.source_id) if result is not None else None
                if (
                    result is None
                    or paired is None
                    or paired["source_kind"] != "observation"
                    or paired["message_index"] != quote.message_index
                ):
                    raise ValueError("Evidence brief command needs its own actual result")
                paired_quote = selected_fact_quote(
                    PublicFactQuote(
                        message_index=quote.message_index,
                        source_id=result.source_id,
                        first_line=result.first_line,
                        last_line=result.last_line,
                    ),
                    messages,
                )
                if not paired_quote.strip():
                    raise ValueError("Executed argument result needs nonempty evidence")
            elif quote.executed_result is not None:
                raise ValueError("Only executed arguments can bundle brief result evidence")


def with_evidence_notes(
    request: list[dict[str, str]], notes: dict[str, Any] | None
) -> list[dict[str, str]]:
    """Attach fallible critic metadata without adding observations or changing assertions."""
    if notes is None:
        return request
    result = json.loads(json.dumps(request))
    payload = json.loads(result[-1]["content"])
    payload.update(
        independent_evidence_notes=notes,
        evidence_notes_scope="Fallible critic metadata generated from earlier original user/tool sources with all assistant assertions withheld. Notes are not observations or standalone proof; cite actual earlier evidence and check every original clause.",
    )
    result[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    return result


async def call_grounded_stage(
    config: CollectionConfig,
    request: list[dict[str, str]],
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
    evidence_brief: bool = False,
    prefix_scope: bool = False,
) -> tuple[str, dict[str, Any]]:
    from gemma4_agent.trajectories.prefix_scope import call_prefix_scope, with_prefix_scope

    plan = None
    if prefix_scope:
        plan = await call_prefix_scope(
            config, messages, directory / "prefix-scope", message_index=message_index
        )
    notes = None
    if evidence_brief:
        text, usage = await structured_call(
            config, directory / "evidence-brief", evidence_brief_request(messages, message_index)
        )
        if not usage["usage_complete"]:
            raise ValueError("Independent evidence brief has incomplete usage")
        brief = parse_stage_record(CausalEvidenceBrief, text)
        validate_evidence_brief(brief, messages, message_index)
        notes = brief.model_dump()
    return await structured_call(
        config,
        directory,
        with_prefix_scope(with_evidence_notes(request, notes), plan),
    )


def audit_grounded_stage(
    config: CollectionConfig,
    request: list[dict[str, str]],
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
    evidence_brief: bool = False,
    prefix_scope: bool = False,
) -> str:
    from gemma4_agent.trajectories.natural_factory import audit_review_answer
    from gemma4_agent.trajectories.prefix_scope import audit_prefix_scope, with_prefix_scope

    plan = None
    if prefix_scope:
        plan = audit_prefix_scope(
            config, messages, directory / "prefix-scope", message_index=message_index
        )
    elif (directory / "prefix-scope").exists():
        raise ValueError("Unregistered independent prefix scope")
    notes = None
    stage = directory / "evidence-brief"
    if evidence_brief:
        if json.loads((stage / "effective_request.json").read_text()) != evidence_brief_request(
            messages, message_index
        ):
            raise ValueError("Evidence brief saw assertions, future or changed public sources")
        check_structured_request(stage, config)
        check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
        audit_review_answer(stage)
        brief = parse_stage_record(CausalEvidenceBrief, (stage / "answer.txt").read_text())
        validate_evidence_brief(brief, messages, message_index)
        notes = brief.model_dump()
    elif stage.exists():
        raise ValueError("Unregistered independent evidence brief")
    expected = with_prefix_scope(with_evidence_notes(request, notes), plan)
    if json.loads((directory / "effective_request.json").read_text()) != expected:
        raise ValueError(
            "Public critic received altered or non-public inputs, including future evidence"
        )
    check_structured_request(directory, config)
    check_provider_lineage(directory, json.loads((directory / "usage.json").read_text()))
    audit_review_answer(directory)
    return (directory / "answer.txt").read_text()


async def call_factual_stage(
    config: CollectionConfig,
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    directory: Path,
    *,
    message_index: int | None,
    evidence_brief: bool = False,
    assertion_review: bool = False,
) -> tuple[str, dict[str, Any]]:
    scope_plan = None
    if assertion_review:
        from gemma4_agent.trajectories.assertion_review import (
            AssertionReview,
            call_assertion_review,
        )

        scope_plan = await call_assertion_review(
            config, messages, directory / "assertion-review", message_index=message_index
        )
    request = factual_request(issue, messages, policy, message_index=message_index)
    if assertion_review:
        assessed = parse_stage_record(
            AssertionReview, (directory / "assertion-review/answer.txt").read_text()
        )
        request = complete_compilation_request(
            config,
            request,
            scope_plan,
            [row.claim_source_id for row in assessed.assessments if row.status == "supported"],
        )
    return await call_grounded_stage(
        config,
        request,
        messages,
        directory,
        message_index=message_index,
        evidence_brief=evidence_brief,
    )


def audit_factual_stage(
    config: CollectionConfig,
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    directory: Path,
    *,
    message_index: int | None,
    evidence_brief: bool = False,
    assertion_review: bool = False,
) -> FactualInventory:
    independent = directory / "assertion-review"
    scope_plan = None
    if assertion_review:
        from gemma4_agent.trajectories.assertion_review import (
            AssertionReview,
            audit_assertion_review,
        )

        scope_plan = audit_assertion_review(
            config, messages, independent, message_index=message_index
        )
    elif independent.exists():
        raise ValueError("Unregistered independent assertion review")
    request = factual_request(issue, messages, policy, message_index=message_index)
    if assertion_review:
        assessed = parse_stage_record(AssertionReview, (independent / "answer.txt").read_text())
        request = complete_compilation_request(
            config,
            request,
            scope_plan,
            [row.claim_source_id for row in assessed.assessments if row.status == "supported"],
        )
    text = audit_grounded_stage(
        config,
        request,
        messages,
        directory,
        message_index=message_index,
        evidence_brief=evidence_brief,
    )
    return parse_factual_inventory(
        text,
        messages,
        message_index=message_index,
        complete_compilation=assertion_review,
    )


def factual_stage_observations(
    inventory: FactualInventory,
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
    assertion_review: bool = False,
) -> dict[str, Any]:
    """Require both original independent judgments without modifying either answer."""
    observations = inventory_observations(inventory, messages, message_index=message_index)
    if assertion_review:
        from gemma4_agent.trajectories.assertion_review import require_assertion_acceptance

        require_assertion_acceptance(
            messages,
            directory / "assertion-review",
            message_index=message_index,
            inventory=inventory,
        )
    return observations
