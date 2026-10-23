import gzip
import json
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator

from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactPlan,
    StrictRecord,
    write_json,
)
from gemma4_agent.trajectories.evidence_compression import (
    PrefixVerdict,
    prefix_review_request,
    require_prefix_acceptance,
)
from gemma4_agent.trajectories.prefix_generation import rationale_request
from gemma4_agent.trajectories.public_derivations import issue_argument_partitions
from gemma4_agent.trajectories.teacher_protocol import require_teacher_options


class ReasoningEvidence(StrictRecord):
    source_index: int = Field(ge=-1)
    source_kind: Literal["issue", "result", "arguments"] = "result"
    quote: str = Field(min_length=1, max_length=300)


class CausalReasoning(StrictRecord):
    analysis: str = Field(min_length=40, max_length=1000)
    evidence: list[ReasoningEvidence] = Field(max_length=4)


class CausalSummary(StrictRecord):
    final: str = Field(min_length=40, max_length=2000)
    evidence: list[ReasoningEvidence] = Field(max_length=4)


class ReasoningDraft(StrictRecord):
    analysis: str = Field(min_length=40, max_length=1000)
    evidence_anchor_ids: list[int] = Field(max_length=4)


class SummaryDraft(StrictRecord):
    final: str = Field(min_length=40, max_length=2000)
    evidence_anchor_ids: list[int] = Field(max_length=4)


class ReasoningClaimCheck(StrictRecord):
    unit_index: int = Field(ge=0)
    kind: Literal["requirement", "observation", "inference", "hypothesis", "decision"]
    assessment: Literal["supported", "plausible_hypothesis", "unsupported", "contradicted"]
    derivation: str = Field(
        min_length=12,
        max_length=600,
        pattern='^[^"\\t\\r\\n]+$',
        description="One or two short plain prose sentences. Refer to names and anchor IDs; do not copy raw source lines or double quotes. No tabs, newlines or repeated whitespace.",
    )
    evidence_anchor_ids: list[int] = Field(max_length=8)

    @field_validator("derivation")
    @classmethod
    def check_plain_prose(cls, value: str) -> str:
        if re.search(r"\s{6,}", value):
            raise ValueError(
                "Critic derivation contains degenerate whitespace rather than a concise explanation"
            )
        return value


class CausalPrefixVerdict(PrefixVerdict):
    problems: list[Annotated[str, Field(max_length=1000, pattern='^[^"\\t\\r\\n]+$')]]
    claim_checks: list[ReasoningClaimCheck] = Field(min_length=1)


def reasoning_units(note: CausalReasoning | CausalSummary) -> list[str]:
    """Partition all annotation text so a critic cannot omit an earlier false sentence."""
    text = note.analysis if isinstance(note, CausalReasoning) else note.final
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)


def require_causal_acceptance(
    verdict: CausalPrefixVerdict,
    note: CausalReasoning | CausalSummary,
    anchors: list[dict[str, Any]],
) -> None:
    """Require actual public derivations for every sentence, without accepting empty flags."""
    if [check.unit_index for check in verdict.claim_checks] != list(
        range(len(reasoning_units(note)))
    ):
        raise ValueError("Reasoning critic omitted, duplicated or reordered an annotation sentence")
    for check in verdict.claim_checks:
        if any(not 0 <= index < len(anchors) for index in check.evidence_anchor_ids):
            raise ValueError("Reasoning critic cited unavailable public evidence")
        if check.assessment in {"unsupported", "contradicted"}:
            raise ValueError(
                f"Reasoning claim {check.unit_index} {check.assessment}: {check.derivation}"
            )
        if check.assessment == "plausible_hypothesis" and check.kind != "hypothesis":
            raise ValueError(
                "Reasoning critic treated a categorical claim as a tentative hypothesis"
            )
        if (
            check.kind in {"requirement", "observation", "inference"}
            and not check.evidence_anchor_ids
        ):
            raise ValueError("Reasoning critic accepted a factual claim without public evidence")
    require_prefix_acceptance(verdict)


def citation_anchors(issue: str, ledger: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    """Offer actual public substrings; the model selects IDs rather than retyping code."""
    sources: list[tuple[int, str, Any]] = [(-1, "issue", issue)]
    for source_index, row in enumerate(ledger[:index]):
        sources.extend(
            [
                (source_index, "result", row["result"]),
                (source_index, "arguments", row["arguments"]),
            ]
        )
    anchors: list[dict[str, Any]] = []
    for source_index, kind, value in sources:
        seen: set[str] = set()
        # The full public prefix remains available. Restrict only the auxiliary
        # citation list, preserving actual line substrings and source identity.
        strings = observation_strings(value)
        lines = [line.strip() for text in strings for line in text.splitlines() if line.strip()]
        lines = [line for line in lines if len(line) <= 300] or [text[:160] for text in strings]
        for line in lines[:256]:
            if line in seen:
                continue
            seen.add(line)
            anchors.append(
                {
                    "anchor_id": len(anchors),
                    "source_index": source_index,
                    "source_kind": kind,
                    "quote": line[:160],
                }
            )
    return anchors


def resolve_draft(
    draft: ReasoningDraft | SummaryDraft, anchors: list[dict[str, Any]]
) -> CausalReasoning | CausalSummary:
    evidence = []
    for anchor_id in draft.evidence_anchor_ids:
        if not 0 <= anchor_id < len(anchors):
            raise ValueError("Reasoning cites an unavailable public evidence anchor")
        evidence.append(
            {key: value for key, value in anchors[anchor_id].items() if key != "anchor_id"}
        )
    if isinstance(draft, ReasoningDraft):
        return CausalReasoning(analysis=draft.analysis, evidence=evidence)
    return CausalSummary(final=draft.final, evidence=evidence)


def observation_strings(value: Any) -> list[str]:
    """Expose only actual decoded observation strings and their canonical JSON."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [json.dumps(value, ensure_ascii=False)] + [
            text for item in value.values() for text in observation_strings(item)
        ]
    if isinstance(value, list):
        return [text for item in value for text in observation_strings(item)]
    return [json.dumps(value)]


def validate_evidence(
    note: CausalReasoning | CausalSummary,
    issue: str,
    ledger: list[dict[str, Any]],
    index: int,
    config: CollectionConfig | None = None,
) -> None:
    """Reject future citations and paraphrased evidence before semantic review."""
    if (
        isinstance(note, CausalReasoning)
        and config is not None
        and len(note.analysis) > config.reasoning_step_characters
    ):
        raise ValueError(
            "Reasoning exceeds the registered per-action character ceiling: "
            f"{len(note.analysis)} > {config.reasoning_step_characters}. "
            "Rewrite one shorter complete thought, usually15-25 words. "
            "Keep the new evidence-to-decision link; do not crop a sentence or recap the whole task."
        )
    for citation in note.evidence:
        if citation.source_index >= index:
            raise ValueError("Reasoning evidence cites a pending or future observation")
        sources = (
            [issue]
            if citation.source_index == -1
            else observation_strings(ledger[citation.source_index][citation.source_kind])
        )
        if not any(citation.quote in text for text in sources):
            raise ValueError(
                "Reasoning evidence quote is absent from the declared visible source: "
                f"source_index={citation.source_index}, quote={citation.quote!r}. "
                "Use the explicit source_index of the actual preceding observation, "
                "and copy a short exact decoded substring from that source."
            )


def reasoning_request(
    config: CollectionConfig,
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    index: int,
    previous: list[dict[str, Any]],
    feedback: str,
    policy: str,
) -> list[dict[str, str]]:
    request = rationale_request(issue, ledger, plan, index, policy)
    payload = json.loads(request[-1]["content"])
    payload["prior_executed_actions_and_observations"] = [
        {"source_index": source_index, **row}
        for source_index, row in enumerate(payload["prior_executed_actions_and_observations"])
    ]
    anchors = citation_anchors(issue, ledger, index)
    schema = (SummaryDraft if index == len(plan.steps) else ReasoningDraft).model_json_schema()
    # A decoder grammar ceiling can force-close a string in mid-sentence. Check
    # length after a complete response and ask for an actual rewrite instead.
    schema["properties"]["final" if index == len(plan.steps) else "analysis"].pop("maxLength")
    schema["properties"]["evidence_anchor_ids"]["items"].update(minimum=0, maximum=len(anchors) - 1)
    payload.update(
        output_schema=schema,
        citation_anchors=anchors,
        prose_limits={
            "maximum_characters": 2000
            if index == len(plan.steps)
            else config.reasoning_step_characters,
            "preferred_action_words": "15-25",
            "require_complete_sentences": True,
            "length_repair": "The executor rejects overlength text and requests a shorter complete rewrite. It never truncates prose.",
        },
        prior_student_reasoning=previous,
        citation_contract="Select evidence_anchor_ids from citation_anchors. The executor copies exact actual public substrings. Arguments describe an executed action, not proof of its success. No pending or future evidence has an anchor.",
        public_revision_feedback=feedback,
        reasoning_scope="Observed evidence -> interpretation or explicit hypothesis -> why this action advances the issue. Do not merely paraphrase tool arguments.",
        public_language_derivations=issue_argument_partitions(issue),
    )
    request[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    return request


def reasoning_review_request(
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    index: int,
    previous: list[dict[str, Any]],
    note: CausalReasoning | CausalSummary,
    policy: str,
) -> list[dict[str, str]]:
    proposed = plan.model_copy(deep=True)
    if isinstance(note, CausalReasoning):
        proposed.steps[index].analysis = note.analysis
    else:
        proposed.final = note.final
    request = prefix_review_request(issue, ledger, proposed, index, policy)
    payload = json.loads(request[-1]["content"])
    # Runtime/timing metadata and private annotations are not evidence either.
    payload["prior_executed_actions_and_observations"] = [
        {
            "source_index": source_index,
            **{key: row[key] for key in ("tool", "arguments", "result")},
        }
        for source_index, row in enumerate(ledger[:index])
    ]
    payload.update(
        cited_evidence=[x.model_dump() for x in note.evidence],
        annotation_units=[
            {"unit_index": unit_index, "text": text}
            for unit_index, text in enumerate(reasoning_units(note))
        ],
        citation_anchors=citation_anchors(issue, ledger, index),
        output_schema=CausalPrefixVerdict.model_json_schema(),
        public_language_derivations=issue_argument_partitions(issue),
        review_contract="Check every unit in order against actual public evidence. Independently derive concrete values and API relations; other student explanations are withheld because they may repeat the same mistake. A later correct sentence does not repair an earlier false one. Report unsupported or contradicted categorical claims, not merely familiar names or plausible conclusions.",
    )
    request[-1]["content"] = json.dumps(payload, ensure_ascii=False)
    return request


def reasoning_plan(plan: CompactPlan, answers: list[dict[str, Any]]) -> CompactPlan:
    if len(answers) != len(plan.steps) + 1:
        raise ValueError("Every retained action and final summary needs actual reasoning")
    return CompactPlan(
        steps=[
            step.model_copy(
                deep=True, update={"analysis": CausalReasoning.model_validate(answer).analysis}
            )
            for step, answer in zip(plan.steps, answers[:-1], strict=True)
        ],
        final=CausalSummary.model_validate(answers[-1]).final,
    )


def reasoning_review_config(config: CollectionConfig) -> CollectionConfig:
    return config.model_copy(
        update={
            "planner_output_tokens": config.reasoning_review_tokens,
            "reasoning_output_tokens": config.reasoning_review_tokens,
            "planner_reasoning_effort": config.reasoning_reviewer_effort,
        }
    )


def repair_feedback(previous: str, retry: int, error: str, candidate: str) -> str:
    failures = json.loads(previous) if previous else []
    failures.append({"attempt": retry, "error": error, "actual_failed_writer_answer": candidate})
    return json.dumps(failures, ensure_ascii=False)


async def generate_reasoning(
    config: CollectionConfig,
    directory: Path,
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    writer_policy: str,
    reviewer_policy: str,
) -> tuple[CompactPlan, list[dict[str, Any]]]:
    """Generate costed prefix-grounded reasoning, repairing only the failed local note."""
    from gemma4_agent.trajectories.provider import structured_call
    from gemma4_agent.trajectories.reasoning_review import review_note

    local = config.model_copy(update={"planner_output_tokens": config.reasoning_output_tokens})
    answers: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    for index in range(len(plan.steps) + 1):
        feedback = ""
        attempts: list[dict[str, Any]] = []
        for retry in range(config.reasoning_attempts):
            stage = directory / f"step-{index}" / f"attempt-{retry}"
            entry: dict[str, Any] = {"attempt": retry, "feedback": feedback, "accepted": False}
            attempts.append(entry)
            try:
                text, _ = await structured_call(
                    local,
                    stage / "writer",
                    reasoning_request(
                        config, issue, ledger, plan, index, answers, feedback, writer_policy
                    ),
                )
                draft = (
                    SummaryDraft.model_validate_json(text)
                    if index == len(plan.steps)
                    else ReasoningDraft.model_validate_json(text)
                )
                note = resolve_draft(draft, citation_anchors(issue, ledger, index))
                validate_evidence(note, issue, ledger, index, config)
                verdict = await review_note(
                    config,
                    stage,
                    reasoning_review_request(
                        issue, ledger, plan, index, answers, note, reviewer_policy
                    ),
                )
                require_causal_acceptance(verdict, note, citation_anchors(issue, ledger, index))
                answers.append(note.model_dump())
                verdicts.append(verdict.model_dump())
                entry["accepted"] = True
                outcomes.append({"index": index, "selected_attempt": retry, "attempts": attempts})
                write_json(
                    directory / "result.json",
                    {"notes": answers, "outcomes": outcomes, "verdicts": verdicts},
                )
                break
            except ValueError as exc:
                error = str(exc)
                candidate_file = stage / "writer/answer.txt"
                candidate = candidate_file.read_text() if candidate_file.exists() else ""
                feedback = repair_feedback(feedback, retry, error, candidate)
                entry["error"] = error
                write_json(stage / "failure.json", entry)
        else:
            raise ValueError(f"Reasoning step {index} failed all local revisions: {feedback}")
    return reasoning_plan(plan, answers), verdicts


def audit_reasoning(
    config: CollectionConfig,
    directory: Path,
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    writer_policy: str,
    reviewer_policy: str,
) -> tuple[CompactPlan, list[dict[str, Any]]]:
    """Recompute every allowed prefix, revision, actual answer, verdict and wire schema."""
    from gemma4_agent.trajectories.audit import check_provider_lineage
    from gemma4_agent.trajectories.reasoning_review import actual_answer, audit_note_review
    from gemma4_agent.trajectories.structured import check_structured_request

    result = json.loads((directory / "result.json").read_text())
    if len(result["outcomes"]) != len(plan.steps) + 1:
        raise ValueError("Missing reasoned action provenance")
    notes: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []
    local = config.model_copy(update={"planner_output_tokens": config.reasoning_output_tokens})
    for index, outcome in enumerate(result["outcomes"]):
        if outcome["index"] != index or len(outcome["attempts"]) > config.reasoning_attempts:
            raise ValueError("Reasoning revision indices or attempt ceiling changed")
        feedback = ""
        for retry, entry in enumerate(outcome["attempts"]):
            if entry["attempt"] != retry or entry["feedback"] != feedback:
                raise ValueError("Reasoning revision feedback changed")
            stage = directory / f"step-{index}" / f"attempt-{retry}"
            writer = stage / "writer"
            check_provider_lineage(writer, json.loads((writer / "usage.json").read_text()))
            check_structured_request(writer, local)
            check_reasoning_cap(writer, local)
            expected = reasoning_request(
                config, issue, ledger, plan, index, notes, feedback, writer_policy
            )
            if expected != json.loads((writer / "effective_request.json").read_text()):
                raise ValueError("Reasoning writer received future or changed context")
            text = ""
            try:
                text = actual_answer(writer)
                draft = (
                    SummaryDraft if index == len(plan.steps) else ReasoningDraft
                ).model_validate_json(text)
                note = resolve_draft(draft, citation_anchors(issue, ledger, index))
                validate_evidence(note, issue, ledger, index, config)
                expected_review = reasoning_review_request(
                    issue, ledger, plan, index, notes, note, reviewer_policy
                )
                verdict = audit_note_review(config, stage, expected_review)
                require_causal_acceptance(verdict, note, citation_anchors(issue, ledger, index))
            except ValueError as exc:
                error = str(exc)
                if entry.get("accepted") or entry.get("error") != error:
                    raise ValueError(
                        "Rejected reasoning revision was rewritten as acceptance"
                    ) from exc
                feedback = repair_feedback(feedback, retry, error, text)
                continue
            if (
                not entry["accepted"]
                or outcome["selected_attempt"] != retry
                or retry != len(outcome["attempts"]) - 1
            ):
                raise ValueError("Reasoning selection differs from actual accepted revision")
            notes.append(note.model_dump())
            verdicts.append(verdict.model_dump())
        if len(notes) != index + 1:
            raise ValueError("Reasoning step has no accepted actual revision")
    if notes != result["notes"] or verdicts != result["verdicts"]:
        raise ValueError("Stored reasoning or prefix verdicts changed")
    return reasoning_plan(plan, notes), verdicts


def check_reasoning_cap(directory: Path, config: CollectionConfig) -> None:
    with gzip.open(directory / "requests.jsonl.gz", "rt") as stream:
        requests = [json.loads(line)["request"] for line in stream]
    for request in requests:
        try:
            require_teacher_options(config, request, config.planner_reasoning_effort)
        except ValueError as exc:
            raise ValueError(
                "Reasoning stage output allocation or sampling contract changed"
            ) from exc
    if any(request.get("max_tokens") != config.reasoning_output_tokens for request in requests):
        raise ValueError("Reasoning stage output allocation or sampling contract changed")
