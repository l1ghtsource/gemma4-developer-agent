import asyncio
import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.causal_reasoning import (
    CausalPrefixVerdict,
    CausalReasoning,
    CausalSummary,
    ReasoningClaimCheck,
    ReasoningDraft,
    audit_reasoning,
    check_reasoning_cap,
    citation_anchors,
    generate_reasoning,
    reasoning_request,
    reasoning_review_request,
    reasoning_units,
    repair_feedback,
    require_causal_acceptance,
    resolve_draft,
    validate_evidence,
)
from gemma4_agent.trajectories.cohort import validate_policy
from gemma4_agent.trajectories.contracts import CollectionConfig, CompactAction, CompactPlan
from gemma4_agent.trajectories.prefix_generation import annotated_messages
from gemma4_agent.trajectories.quality import reasoning_mask_errors
from gemma4_agent.trajectories.sandbox import execute_plan


@pytest.fixture
def configuration() -> CollectionConfig:
    return CollectionConfig(
        version="teacher_factory_v7",
        mode="reference_rollout",
        rationale_mode="causal_reasoning",
        structured_output="json_schema",
        docker_host="test",
        gemma_tokenizer="test",
    )


@pytest.fixture
def execution() -> tuple[CompactPlan, list[dict[str, Any]]]:
    return CompactPlan(
        steps=[
            CompactAction(
                tool_name="read_file",
                arguments={"filepath": "core.py"},
                analysis="PRIVATE_FUTURE_TEXT",
            ),
            CompactAction(tool_name="run_command", arguments={"command": "pytest tests"}),
        ]
    ), [
        {
            "tool": "read_file",
            "arguments": {"filepath": "core.py"},
            "result": {"stdout": "source flag defaults to False"},
            "private_reasoning": "PRIVATE_GOLD",
        },
        {
            "tool": "run_command",
            "arguments": {"command": "pytest tests"},
            "result": {"stdout": "FUTURE_RESULT"},
        },
    ]


def test_reasoning_writer_has_only_public_prefix(
    configuration: CollectionConfig, execution: tuple[CompactPlan, list[dict[str, Any]]]
) -> None:
    plan, ledger = execution
    request = reasoning_request(configuration, "original issue", ledger, plan, 1, [], "", "policy")
    text = json.dumps(request)
    assert "PRIVATE_" not in text
    assert "FUTURE_RESULT" not in text
    payload = json.loads(request[-1]["content"])
    assert all(anchor["source_index"] < 1 for anchor in payload["citation_anchors"])
    assert "analysis" not in payload["pending_action"]
    assert payload["prior_executed_actions_and_observations"][0]["source_index"] == 0
    assert "maxLength" not in payload["output_schema"]["properties"]["analysis"]
    assert payload["prose_limits"]["maximum_characters"] == configuration.reasoning_step_characters


@pytest.mark.parametrize(
    ("source", "quote", "match"),
    [
        (1, "FUTURE_RESULT", "pending or future"),
        (0, "flag defaults to True", "absent"),
        (-1, "private answer", "absent"),
    ],
)
def test_reasoning_cannot_cite_future_or_rewrite_observation(
    execution: tuple[CompactPlan, list[dict[str, Any]]], source: int, quote: str, match: str
) -> None:
    _, ledger = execution
    note = CausalReasoning(
        analysis="The observed source motivates checking the issue behavior.",
        evidence=[{"source_index": source, "quote": quote}],
    )
    with pytest.raises(ValueError, match=match):
        validate_evidence(note, "original issue", ledger, 1)


@pytest.mark.parametrize("first_failure", ["citation", "missing_answer"])
def test_actual_reasoning_revision_and_independent_audit(
    first_failure: str,
    configuration: CollectionConfig,
    execution: tuple[CompactPlan, list[dict[str, Any]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected, ledger = execution
    counters = {"writer": 0, "reviewer": 0}

    async def call(_: Any, directory: Path, request: list[dict[str, str]]) -> tuple[str, Any]:
        directory.mkdir(parents=True)
        counters[directory.name] += 1
        (directory / "effective_request.json").write_text(json.dumps(request))
        (directory / "usage.json").write_text('{"fixture":true}')
        payload = json.loads(request[-1]["content"])
        if (
            directory.name == "writer"
            and counters["writer"] == 1
            and first_failure == "missing_answer"
        ):
            with gzip.open(directory / "provider.jsonl.gz", "wt") as stream:
                stream.write(
                    json.dumps({"response": {"choices": [{"message": {"content": None}}]}}) + "\n"
                )
            raise ValueError("Stage has no completed costed answer")
        if directory.name == "writer":
            key = (
                "final" if payload["pending_action"].get("kind") == "final_summary" else "analysis"
            )
            note = "The issue needs source context before choosing the smallest appropriate correction."
            evidence = []
            if counters["writer"] == 1:
                evidence = [len(payload["citation_anchors"])]
            answer = {key: note, "evidence_anchor_ids": evidence}
        else:
            answer = {
                "decision": "accept",
                "uses_only_available_evidence": True,
                "no_future_observation_claims": True,
                "problems": [],
                "claim_checks": [
                    {
                        "unit_index": unit["unit_index"],
                        "kind": "decision",
                        "assessment": "supported",
                        "derivation": "Source inspection is an appropriate proposed navigation action.",
                        "evidence_anchor_ids": [],
                    }
                    for unit in payload["annotation_units"]
                ],
            }
        text = json.dumps(answer)
        (directory / "answer.txt").write_text(text)
        with gzip.open(directory / "provider.jsonl.gz", "wt") as stream:
            stream.write(
                json.dumps({"response": {"choices": [{"message": {"content": text}}]}}) + "\n"
            )
        return text, {"fixture": True}

    monkeypatch.setattr("gemma4_agent.trajectories.provider.structured_call", call)
    monkeypatch.setattr("gemma4_agent.trajectories.audit.check_provider_lineage", lambda *_: None)
    monkeypatch.setattr(
        "gemma4_agent.trajectories.structured.check_structured_request", lambda *_: None
    )
    monkeypatch.setattr(
        "gemma4_agent.trajectories.causal_reasoning.check_reasoning_cap", lambda *_: None
    )
    reasoned, verdicts = asyncio.run(
        generate_reasoning(configuration, tmp_path, "issue", ledger, selected, "writer", "critic")
    )
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["outcomes"][0]["selected_attempt"] == 1
    assert counters == {"writer": 4, "reviewer": 3}
    assert all(s.analysis for s in reasoned.steps)
    assert audit_reasoning(
        configuration, tmp_path, "issue", ledger, selected, "writer", "critic"
    ) == (reasoned, verdicts)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "issue"},
    ]
    tools = {r["tool"]: lambda output=r["result"], **_: deepcopy(output) for r in ledger}
    execute_plan(selected.steps, tools, messages)
    updated = annotated_messages(messages, reasoned)
    assert [m for m in updated if m["role"] == "tool"] == [
        m for m in messages if m["role"] == "tool"
    ]
    assert all(m.get("reasoning_content") for m in updated if m.get("tool_calls"))
    path = tmp_path / "step-1/attempt-0/writer/effective_request.json"
    request = json.loads(path.read_text())
    payload = json.loads(request[-1]["content"])
    payload["prior_executed_actions_and_observations"] = ledger
    request[-1]["content"] = json.dumps(payload)
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match=r"changed context|rewritten as acceptance"):
        audit_reasoning(configuration, tmp_path, "issue", ledger, selected, "writer", "critic")


def test_version7_requires_explicit_reasoning_policies(
    configuration: CollectionConfig, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="frozen reasoning"):
        validate_policy(configuration, tmp_path)


def test_causal_critic_cannot_echo_prior_student_errors(
    execution: tuple[CompactPlan, list[dict[str, Any]]],
) -> None:
    plan, ledger = execution
    note = CausalReasoning(
        analysis="The flag defaults to False. I will check its public caller before editing.",
        evidence=[],
    )
    request = reasoning_review_request(
        "issue", ledger, plan, 1, [{"analysis": "PRIOR_STUDENT_MISTAKE"}], note, "policy"
    )
    payload = json.loads(request[-1]["content"])
    assert "PRIOR_STUDENT_MISTAKE" not in json.dumps(request)
    assert [unit["text"] for unit in payload["annotation_units"]] == reasoning_units(note)
    assert "claim_checks" in payload["output_schema"]["required"]
    assert "FUTURE_RESULT" not in json.dumps(request)


@pytest.mark.parametrize(
    "derivation",
    [
        'The source contains "italic" code.',
        "The source adds code.\t\t",
        "The source adds code." + " " * 12,
        "x" * 601,
    ],
)
def test_controller_proof_cannot_degenerate_into_quoted_source_or_padding(derivation: str) -> None:
    with pytest.raises(ValueError, match="validation error"):
        ReasoningClaimCheck(
            unit_index=0,
            kind="inference",
            assessment="supported",
            derivation=derivation,
            evidence_anchor_ids=[0],
        )
    # These are critic-only format constraints, never restrictions on student reasoning.
    CausalReasoning(
        analysis='The observed source maps the "italic" attribute to code3, so I will check emission.',
        evidence=[],
    )


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"claim_checks": []}, "validation"),
        ({"unit_index": 1}, "omitted"),
        ({"assessment": "contradicted"}, "contradicted"),
        ({"assessment": "unsupported"}, "unsupported"),
        ({"kind": "observation", "assessment": "plausible_hypothesis"}, "categorical"),
        ({"kind": "inference", "evidence_anchor_ids": []}, "without public evidence"),
        ({"evidence_anchor_ids": [9999]}, "unavailable"),
    ],
)
def test_accept_flags_cannot_bypass_actual_sentence_claim_checks(
    change: dict[str, Any], error: str
) -> None:
    note = CausalReasoning(
        analysis="I will inspect the public caller before choosing an edit.", evidence=[]
    )
    check = {
        "unit_index": 0,
        "kind": "decision",
        "assessment": "supported",
        "derivation": "Public source inspection is the proposed next navigation action.",
        "evidence_anchor_ids": [],
    }
    data = {
        "decision": "accept",
        "uses_only_available_evidence": True,
        "no_future_observation_claims": True,
        "problems": [],
        "claim_checks": [check | change] if "claim_checks" not in change else [],
    }
    with pytest.raises(ValueError, match=None if error == "validation" else error):
        require_causal_acceptance(CausalPrefixVerdict.model_validate(data), note, [])


def test_reasoning_character_ceiling_is_independently_checked(
    configuration: CollectionConfig,
) -> None:
    note = CausalReasoning(analysis="x" * 701, evidence=[])
    with pytest.raises(ValueError, match="character ceiling"):
        validate_evidence(note, "issue", [], 0, configuration)


def test_final_summary_uses_plan_limit_without_truncating_factual_text() -> None:
    summary = "The source and actual public checks support this correction. " * 22
    note = CausalSummary(final=summary, evidence=[])
    plan = CompactPlan(
        steps=[CompactAction(tool_name="read_file", arguments={"filepath": "core.py"})],
        final=note.final,
    )
    assert len(summary) > 1000
    assert plan.final == summary


def test_anchor_selection_preserves_exact_source_bytes_and_excludes_future(
    execution: tuple[CompactPlan, list[dict[str, Any]]],
) -> None:
    _, ledger = execution
    ledger[0]["result"]["stdout"] = 'kind="CALLS" and defaults["enabled"] = False'
    anchors = citation_anchors("issue", ledger, 1)
    assert "FUTURE_RESULT" not in json.dumps(anchors)
    selected = next(
        anchor for anchor in anchors if anchor["quote"] == ledger[0]["result"]["stdout"]
    )
    note = resolve_draft(
        ReasoningDraft(
            analysis="The observed default is disabled, so the caller needs the explicit option.",
            evidence_anchor_ids=[selected["anchor_id"]],
        ),
        anchors,
    )
    assert isinstance(note, CausalReasoning)
    assert note.evidence[0].quote == ledger[0]["result"]["stdout"]
    validate_evidence(note, "issue", ledger, 1)
    with pytest.raises(ValueError, match="unavailable"):
        resolve_draft(
            ReasoningDraft(analysis=note.analysis, evidence_anchor_ids=[len(anchors)]), anchors
        )


@pytest.mark.parametrize("changed", [{}, {"max_tokens": 32768}, {"model": "other"}])
def test_reasoning_wire_allocation_is_not_the_large_compression_budget(
    configuration: CollectionConfig, tmp_path: Path, changed: dict[str, Any]
) -> None:
    request = {
        "max_tokens": configuration.reasoning_output_tokens,
        "model": configuration.model,
        "chat_template_kwargs": {"reasoning_effort": configuration.planner_reasoning_effort},
        **changed,
    }
    with gzip.open(tmp_path / "requests.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"request": request}) + "\n")
    if changed:
        with pytest.raises(ValueError, match="allocation"):
            check_reasoning_cap(tmp_path, configuration)
    else:
        check_reasoning_cap(tmp_path, configuration)


def test_reasoning_tokens_are_actual_loss_targets() -> None:
    class Tokenizer:
        def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            text = ""
            for m in messages:
                text += (
                    ("ASSISTANT" + m["reasoning_content"])
                    if m.get("tool_calls")
                    else m.get("content", "")
                )
            return text + ("ASSISTANT" if kwargs.get("add_generation_prompt") else "")

        def __call__(self, text: str, **_: Any) -> dict[str, Any]:
            return {
                "input_ids": [ord(c) for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

    tokenizer = Tokenizer()
    messages = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "issue"},
        {
            "role": "assistant",
            "reasoning_content": "The source observation supports checking the suspected branch.",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {}}}],
        },
    ]
    text = tokenizer.apply_chat_template(messages)
    record = {
        "messages": messages,
        "tools": [],
        "encoding": {
            "input_ids": [ord(c) for c in text],
            "loss_mask": [0] * 10 + [1] * (len(text) - 10),
        },
    }
    assert reasoning_mask_errors(record, tokenizer) == []
    record["encoding"]["loss_mask"][-1] = 0
    assert reasoning_mask_errors(record, tokenizer) == ["reasoning_not_loss_target:2"]


def test_length_repair_does_not_forget_the_previous_factual_correction() -> None:
    first = repair_feedback("", 0, "The selected argument is arg1, not arg0", "wrong arg0 note")
    second = repair_feedback(
        first, 1, "Too long; rewrite a complete shorter thought", "correct arg1 note"
    )
    failures = json.loads(second)
    assert failures[0]["error"] == "The selected argument is arg1, not arg0"
    assert failures[1]["actual_failed_writer_answer"] == "correct arg1 note"
