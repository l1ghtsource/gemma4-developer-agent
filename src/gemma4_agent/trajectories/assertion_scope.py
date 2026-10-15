import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.trajectories.assertion_review import (
    ASSERTION_ASSESSMENT_LIMIT,
    assertion_scope_context,
)
from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord
from gemma4_agent.trajectories.provider import structured_call
from gemma4_agent.trajectories.structured import check_structured_request, parse_stage_record


class AssertionScopeQuestion(StrictRecord):
    claim_source_id: str
    scope: Literal["general_or_exclusive", "bounded_or_local", "unclear"]
    verification_question: str = Field(min_length=12, max_length=240)


class AssertionScopePlan(StrictRecord):
    questions: list[AssertionScopeQuestion] = Field(max_length=ASSERTION_ASSESSMENT_LIMIT)


def assertion_scope_request(
    messages: list[dict[str, Any]], message_index: int | None
) -> list[dict[str, str]]:
    """Plan checks from original language without evidence-dependent probe metadata."""
    context = assertion_scope_context(messages, message_index)
    assertions = [
        {key: row[key] for key in ["source_id", "message_index", "text"]}
        for row in context.pop("assertions")
    ]
    return [
        {
            "role": "system",
            "content": (Path(__file__).parent / "prompts/natural_assertion_scope.md").read_text(),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "scope_assertions": assertions,
                    **context,
                    "scope": "Exact original target fragments and earlier untrusted assistant discourse/passive original instructions only. All user/tool evidence and evidence-dependent probe kinds, pending actions, future messages, briefs and judgments are withheld. Plan questions about the original claimed scope; do not decide truth or rewrite the solver response.",
                    "output_schema": AssertionScopePlan.model_json_schema(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def validate_assertion_scope(
    plan: AssertionScopePlan, messages: list[dict[str, Any]], message_index: int | None
) -> None:
    expected = json.loads(assertion_scope_request(messages, message_index)[-1]["content"])[
        "scope_assertions"
    ]
    if [row.claim_source_id for row in plan.questions] != [row["source_id"] for row in expected]:
        raise ValueError("Scope plan omitted, duplicated or reordered an original fragment")


async def call_assertion_scope(
    config: CollectionConfig,
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
) -> dict[str, Any]:
    text, usage = await structured_call(
        config, directory, assertion_scope_request(messages, message_index)
    )
    if not usage["usage_complete"]:
        raise ValueError("Independent assertion scope planning has incomplete usage")
    plan = parse_stage_record(AssertionScopePlan, text)
    validate_assertion_scope(plan, messages, message_index)
    return plan.model_dump()


def audit_assertion_scope(
    config: CollectionConfig,
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
) -> dict[str, Any]:
    from gemma4_agent.trajectories.natural_factory import audit_review_answer

    if json.loads((directory / "effective_request.json").read_text()) != assertion_scope_request(
        messages, message_index
    ):
        raise ValueError("Scope planner saw evidence, altered assertions or undeclared context")
    check_structured_request(directory, config)
    check_provider_lineage(directory, json.loads((directory / "usage.json").read_text()))
    audit_review_answer(directory)
    plan = parse_stage_record(AssertionScopePlan, (directory / "answer.txt").read_text())
    validate_assertion_scope(plan, messages, message_index)
    return plan.model_dump()
