import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.trajectories.assertion_review import assertion_scope_context
from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord
from gemma4_agent.trajectories.provider import structured_call
from gemma4_agent.trajectories.structured import check_structured_request, parse_stage_record


class PrefixScopeQuestion(StrictRecord):
    claim_source_id: str
    claimed_time: Literal[
        "future_goal", "pending_action_specific", "completed_observation", "other", "unclear"
    ]
    verification_question: str = Field(min_length=12, max_length=240)


class PrefixScopePlan(StrictRecord):
    questions: list[PrefixScopeQuestion] = Field(max_length=256)


def prefix_scope_request(
    messages: list[dict[str, Any]], message_index: int | None
) -> list[dict[str, str]]:
    """Interpret original language before seeing the pending command or its evidence."""
    context = assertion_scope_context(messages, message_index)
    assertions = [
        {key: row[key] for key in ["source_id", "message_index", "text"]}
        for row in context.pop("assertions")
    ]
    return [
        {
            "role": "system",
            "content": (Path(__file__).parent / "prompts/natural_prefix_scope.md").read_text(),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "prefix_scope_assertions": assertions,
                    **context,
                    "scope": "Original target language and untrusted earlier assistant discourse/passive instructions only. All user/tool evidence, tool names/arguments, pending actions, future messages and critic judgments are withheld. Questions describe the original claim; they do not establish truth or command fidelity.",
                    "output_schema": PrefixScopePlan.model_json_schema(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def validate_prefix_scope(
    plan: PrefixScopePlan, messages: list[dict[str, Any]], message_index: int | None
) -> None:
    original = json.loads(prefix_scope_request(messages, message_index)[-1]["content"])
    if [q.claim_source_id for q in plan.questions] != [
        row["source_id"] for row in original["prefix_scope_assertions"]
    ]:
        raise ValueError("Prefix scope omitted, duplicated or reordered an original fragment")


def with_prefix_scope(
    request: list[dict[str, str]], plan: dict[str, Any] | None
) -> list[dict[str, str]]:
    if plan is None:
        return request
    result = json.loads(json.dumps(request))
    payload = json.loads(result[-1]["content"])
    if "pending_generated_message" not in payload:
        raise ValueError("Prefix scope requires an actual pending-message review")
    payload["independent_prefix_scope_questions"] = plan
    payload["prefix_scope_questions_status"] = (
        "Fallible interpretation of original language, generated without evidence or pending "
        "actions. Not observations, proof, a verdict, permission or solver feedback. Check every "
        "clause against the unchanged original response, actual pending action and earlier "
        "evidence. A future multi-step goal need not fit one command; an explicit current-command "
        "promise or completed-result claim still requires its full stated scope. A plan label "
        "cannot excuse an adjacent unsupported factual assertion or an impermissible action."
    )
    result[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    return result


def empty_prefix_scope_receipt(
    request: list[dict[str, str]], message_index: int | None
) -> dict[str, Any] | None:
    """Record absence of target language without inventing a model response or verdict."""
    if json.loads(request[-1]["content"])["prefix_scope_assertions"]:
        return None
    return {
        "schema": "empty_prefix_scope_v1",
        "message_index": message_index,
        "scope_request_sha256": hashlib.sha256(
            json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "questions": [],
        "model_called": False,
        "provider_usage_created": False,
        "public_review_still_required": True,
    }


async def call_prefix_scope(
    config: CollectionConfig,
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
) -> dict[str, Any]:
    request = prefix_scope_request(messages, message_index)
    empty = empty_prefix_scope_receipt(request, message_index)
    if empty is not None:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "empty-scope.json").write_text(json.dumps(empty, indent=2) + "\n")
        return {"questions": []}
    text, usage = await structured_call(config, directory, request)
    if not usage["usage_complete"]:
        raise ValueError("Independent prefix scope has incomplete usage")
    plan = parse_stage_record(PrefixScopePlan, text)
    validate_prefix_scope(plan, messages, message_index)
    return plan.model_dump()


def audit_prefix_scope(
    config: CollectionConfig,
    messages: list[dict[str, Any]],
    directory: Path,
    *,
    message_index: int | None,
) -> dict[str, Any]:
    from gemma4_agent.trajectories.natural_factory import audit_review_answer

    request = prefix_scope_request(messages, message_index)
    empty = empty_prefix_scope_receipt(request, message_index)
    receipt = directory / "empty-scope.json"
    if empty is not None:
        if (
            not directory.is_dir()
            or {p.name for p in directory.iterdir()} != {receipt.name}
            or json.loads(receipt.read_text()) != empty
        ):
            raise ValueError("Empty prefix scope receipt or artifact boundary changed")
        return {"questions": []}
    if receipt.exists():
        raise ValueError("Empty prefix scope receipt cannot cover nonempty target language")
    if json.loads((directory / "effective_request.json").read_text()) != request:
        raise ValueError("Prefix scope saw altered language, evidence or pending actions")
    check_structured_request(directory, config)
    check_provider_lineage(directory, json.loads((directory / "usage.json").read_text()))
    audit_review_answer(directory)
    plan = parse_stage_record(PrefixScopePlan, (directory / "answer.txt").read_text())
    validate_prefix_scope(plan, messages, message_index)
    return plan.model_dump()
