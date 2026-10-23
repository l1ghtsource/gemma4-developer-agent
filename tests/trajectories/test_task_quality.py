import asyncio
import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.task_quality import (
    QUESTIONS,
    REQUIRED_SOURCES,
    TaskQualityCase,
    TaskQualityVerdict,
    audit_task_quality_verdict,
    parse_task_quality_verdict,
    review_task_quality,
    task_quality_request,
)
from gemma4_agent.trajectories.task_quality_study import digest_case, run_task_quality_study


@pytest.fixture
def case() -> TaskQualityCase:
    return TaskQualityCase(
        task_id="owner__project-1",
        repo="owner/project",
        base_commit="a" * 40,
        original_issue="Unicode names must round-trip. Expected: café.\nThe current result loses é.",
        production_diff="--- a/names.py\n+++ b/names.py\n@@ -1 +1 @@\n-return name.encode()\n+return name\n",
        withheld_test_diff="--- a/test_names.py\n+++ b/test_names.py\n@@ -0,0 +1 @@\n+assert roundtrip('café') == 'café'\n",
    )


@pytest.fixture
def verdict_data(case: TaskQualityCase) -> dict[str, Any]:
    return {
        "assessments": [
            {
                "question": question,
                "status": "pass",
                "explanation": "Synthetic judgment for request and citation controls only.",
                "evidence": [
                    {
                        "source": name,
                        "quote": case.sources()[name],
                    }
                    for name in sorted(REQUIRED_SOURCES[question])
                ],
            }
            for question in QUESTIONS
        ]
    }


def test_complete_original_sources_remain_private_judge_data(case: TaskQualityCase) -> None:
    messages = task_quality_request(case, "Judge untrusted sources.")
    payload = json.loads(messages[1]["content"])
    assert payload["sources"] == case.sources()
    assert messages[0]["content"] == "Judge untrusted sources."
    assert "task_id" not in payload
    assert "expected" not in payload
    assert payload["questions_in_required_order"] == list(QUESTIONS)
    positions = payload["output_schema"]["properties"]["assessments"]["prefixItems"]
    assert [v["properties"]["question"]["const"] for v in positions] == list(QUESTIONS)


def test_task_id_is_not_a_semantic_model_input(case: TaskQualityCase) -> None:
    alias = case.model_copy(update={"task_id": "another-registration-id"})
    assert task_quality_request(case, "Policy") == task_quality_request(alias, "Policy")


@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_escaped_original_quotes_survive_the_transport_schema_and_strict_decoder(
    case: TaskQualityCase, verdict_data: dict[str, Any], ensure_ascii: bool
) -> None:
    payload = json.loads(task_quality_request(case, "Policy")[1]["content"])
    definitions = payload["output_schema"]["$defs"]
    for definition, field in [
        ("TaskQualityAssessment", "explanation"),
        ("TaskQualityQuote", "quote"),
    ]:
        assert "maxLength" not in definitions[definition]["properties"][field]
    text = json.dumps(verdict_data, ensure_ascii=ensure_ascii)
    parsed = parse_task_quality_verdict(text)
    assert parsed.model_dump() == verdict_data
    assert audit_task_quality_verdict(case, parsed)["citation_consistency_passed"] is True


@pytest.mark.parametrize(
    ("field", "length"), [("quote", 0), ("quote", 1601), ("explanation", 0), ("explanation", 2001)]
)
def test_wire_string_compatibility_preserves_decoded_length_refusals(
    verdict_data: dict[str, Any], field: str, length: int
) -> None:
    assessment = verdict_data["assessments"][0]
    target = assessment["evidence"][0] if field == "quote" else assessment
    target[field] = "x" * length
    with pytest.raises(ValidationError):
        parse_task_quality_verdict(json.dumps(verdict_data))


def test_unicode_evidence_is_located_in_the_original_source(
    case: TaskQualityCase, verdict_data: dict[str, Any]
) -> None:
    verdict = TaskQualityVerdict.model_validate(verdict_data)
    result = audit_task_quality_verdict(case, verdict)
    assert result["task_semantics_passed"] is True
    assert result["training_qualified"] is False
    assert result["independent_semantic_truth_proven"] is False
    assert result["matched_evidence"][0]["first_end"] == len(case.original_issue)


@pytest.mark.parametrize("status", ["refuse", "uncertain"])
@pytest.mark.parametrize("index", range(4))
def test_any_nonpass_keeps_task_out_of_semantics_approved_subset(
    case: TaskQualityCase, verdict_data: dict[str, Any], status: str, index: int
) -> None:
    verdict_data["assessments"][index]["status"] = status
    result = audit_task_quality_verdict(case, TaskQualityVerdict.model_validate(verdict_data))
    assert result["task_semantics_passed"] is False


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "extra"])
def test_all_questions_required_once_in_original_order(
    verdict_data: dict[str, Any], mutation: str
) -> None:
    rows = verdict_data["assessments"]
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[1] = rows[0]
    elif mutation == "reordered":
        rows.reverse()
    else:
        rows.append(rows[0])
    with pytest.raises(ValidationError):
        TaskQualityVerdict.model_validate(verdict_data)


@pytest.mark.parametrize("question", ["patch_alignment", "test_alignment"])
def test_pass_cannot_cite_issue_alone_for_private_diff_alignment(
    case: TaskQualityCase, verdict_data: dict[str, Any], question: str
) -> None:
    row = next(r for r in verdict_data["assessments"] if r["question"] == question)
    row["evidence"] = [e for e in row["evidence"] if e["source"] == "original_issue"]
    with pytest.raises(ValueError, match="required source roles"):
        audit_task_quality_verdict(case, TaskQualityVerdict.model_validate(verdict_data))


@pytest.mark.parametrize("mutation", ["wrong_text", "wrong_source", "whitespace"])
def test_quotes_must_match_original_sources_exactly(
    case: TaskQualityCase, verdict_data: dict[str, Any], mutation: str
) -> None:
    quote = verdict_data["assessments"][0]["evidence"][0]
    if mutation == "wrong_text":
        quote["quote"] = "A fabricated source claim."
    elif mutation == "wrong_source":
        quote["source"] = "production_diff"
    else:
        quote["quote"] = " "
    with pytest.raises(ValueError, match="original source"):
        audit_task_quality_verdict(case, TaskQualityVerdict.model_validate(verdict_data))


@pytest.mark.parametrize("value", [1.0, True, "1"])
def test_unrequested_quote_fields_are_refused(verdict_data: dict[str, Any], value: Any) -> None:
    verdict_data["assessments"][0]["evidence"][0]["start"] = value
    with pytest.raises(ValidationError):
        TaskQualityVerdict.model_validate(verdict_data)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ('{"assessments":[],"assessments":[]}', "Duplicate"),
        ('{"x":NaN}', "Nonfinite"),
        ("```json\n{}\n```", "Expecting value"),
        ("{} trailing", "Extra data"),
    ],
)
def test_original_json_is_not_repaired(text: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_task_quality_verdict(text)


@pytest.mark.parametrize("source", ["original_issue", "production_diff", "withheld_test_diff"])
def test_missing_or_blank_source_refuses_before_model_call(
    case: TaskQualityCase, source: str
) -> None:
    with pytest.raises(ValidationError, match="nonblank"):
        TaskQualityCase.model_validate(case.model_dump() | {source: " \n"})


def test_consistent_synthetic_wrong_judgment_is_not_truth_proof(
    case: TaskQualityCase, verdict_data: dict[str, Any]
) -> None:
    leaked = case.model_copy(update={"original_issue": "The exact solution is: return name."})
    issue_quote = {
        "source": "original_issue",
        "quote": leaked.original_issue,
    }
    for row in verdict_data["assessments"]:
        row["evidence"] = [
            issue_quote if e["source"] == "original_issue" else e for e in row["evidence"]
        ]
    result = audit_task_quality_verdict(leaked, TaskQualityVerdict.model_validate(verdict_data))
    assert result["citation_consistency_passed"] is True
    assert result["independent_semantic_truth_proven"] is False


@pytest.mark.parametrize("mutation", [None, "truncated", "swapped_context", "swapped_answer"])
def test_one_original_costed_judge_answer_bound_to_actual_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: TaskQualityCase,
    verdict_data: dict[str, Any],
    mutation: str | None,
) -> None:
    text = json.dumps(verdict_data)
    calls = []

    async def fake_call(config: Any, output: Path, messages: list[dict[str, str]]) -> Any:
        calls.append(messages)
        output.mkdir()
        row = {
            "request": {"messages": [] if mutation == "swapped_context" else messages},
            "response": {
                "choices": [
                    {
                        "finish_reason": "length" if mutation == "truncated" else "stop",
                        "message": {"content": "{}" if mutation == "swapped_answer" else text},
                    }
                ]
            },
        }
        with gzip.open(output / "provider.jsonl.gz", "wt") as f:
            f.write(json.dumps(row) + "\n")
        return text, {"usage_complete": True, "prompt_tokens": 10, "completion_tokens": 20}

    monkeypatch.setattr("gemma4_agent.trajectories.task_quality.structured_call", fake_call)
    config = CollectionConfig(
        teacher_protocol="deepseek_api",
        model="deepseek-flash",
        docker_host="unix:///mock.sock",
        gemma_tokenizer="mock-tokenizer",
    )
    output = tmp_path / "review"
    if mutation is None:
        result = asyncio.run(review_task_quality(config, case, "Private policy", output))
        assert result["task_semantics_passed"] is True
        assert result["training_qualified"] is False
    else:
        with pytest.raises(ValueError, match=r"original|context"):
            asyncio.run(review_task_quality(config, case, "Private policy", output))
    assert len(calls) == 1

    with pytest.raises(FileExistsError):
        asyncio.run(review_task_quality(config, case, "Private policy", output))
    assert len(calls) == 1


@pytest.fixture
def study(tmp_path: Path, case: TaskQualityCase) -> Path:
    from gemma4_agent.trajectories.contracts import digest, write_json

    config = CollectionConfig(
        teacher_protocol="deepseek_api",
        model="deepseek-flash",
        docker_host="unix:///mock.sock",
        gemma_tokenizer="mock-tokenizer",
    )
    config_path = tmp_path / "config.json"
    write_json(config_path, config.model_dump())
    policy = tmp_path / "policy.md"
    policy.write_text("Private synthetic task judge policy.")
    cases = [
        case.model_copy(update={"task_id": f"case-{i}", "base_commit": f"{i:040x}"})
        for i in range(3)
    ]
    inputs = tmp_path / "cases.jsonl"
    inputs.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    path = tmp_path / "registration.json"
    write_json(
        path,
        {
            "scope": "private_task_quality_study_v1",
            "training_qualified": False,
            "actor_access_to_judgments": False,
            "retry_failed_cases": False,
            "input_hashes": {str(p): digest(p) for p in [config_path, inputs, policy]},
            "config": str(config_path),
            "cases": str(inputs),
            "policy": str(policy),
            "ids": [c.task_id for c in cases],
            "request_limit": len(cases),
            "workers": 2,
            "case_seconds": 10,
            "purpose": "candidate_task_review",
            "output": str(tmp_path / "output"),
            "candidate_bindings": {
                c.task_id: {
                    "candidate_for_task_semantic_review": True,
                    "case_sha256": digest_case(c),
                }
                for c in cases
            },
        },
    )
    return path


@pytest.mark.parametrize(
    "mutation",
    [
        "context_changed",
        "unbound_policy",
        "unapproved_origin",
        "request_budget",
        "workers",
        "retry",
        "protocol",
    ],
)
def test_study_refuses_changed_inputs_and_undeclared_scope_before_model_call(
    study: Path,
    mutation: str,
) -> None:
    from gemma4_agent.trajectories.contracts import digest

    reg = json.loads(study.read_text())
    if mutation == "context_changed":
        Path(reg["policy"]).write_text("A different policy.")
    elif mutation == "unbound_policy":
        del reg["input_hashes"][reg["policy"]]
    elif mutation == "unapproved_origin":
        reg["candidate_bindings"][reg["ids"][0]]["candidate_for_task_semantic_review"] = False
    elif mutation == "request_budget":
        reg["request_limit"] += 1
    elif mutation == "workers":
        reg["workers"] = 3
    elif mutation == "retry":
        reg["retry_failed_cases"] = True
    else:
        path = Path(reg["config"])
        config = json.loads(path.read_text())
        config["teacher_protocol"] = "glm_vllm"
        path.write_text(json.dumps(config))
        reg["input_hashes"][str(path)] = digest(path)
    study.write_text(json.dumps(reg))
    with pytest.raises(ValueError, match=r"changed|binding|profile"):
        asyncio.run(run_task_quality_study(study))
    assert not Path(reg["output"]).exists()


def test_study_keeps_each_failure_runs_other_cases_and_never_retries(
    study: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = 0
    peak = 0
    called = []

    async def fake_judge(config: Any, case: TaskQualityCase, policy: str, output: Path) -> Any:
        nonlocal active, peak
        called.append(case.task_id)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        if case.task_id == "case-1":
            raise ValueError("Synthetic malformed original answer")
        return {"task_semantics_passed": True, "training_qualified": False}

    monkeypatch.setattr(
        "gemma4_agent.trajectories.task_quality_study.review_task_quality", fake_judge
    )
    report = asyncio.run(run_task_quality_study(study))
    assert report["closed"] == 3
    assert report["statuses"] == {"completed": 2, "technical_failure": 1}
    assert report["task_semantics_passed"] == 2
    assert report["training_qualified"] is False
    assert sorted(called) == ["case-0", "case-1", "case-2"]
    assert peak == 2
    with pytest.raises(FileExistsError):
        asyncio.run(run_task_quality_study(study))


def test_study_detects_causal_duplicates_despite_different_task_ids(study: Path) -> None:
    from gemma4_agent.trajectories.contracts import digest

    reg = json.loads(study.read_text())
    path = Path(reg["cases"])
    cases = [TaskQualityCase.model_validate_json(line) for line in path.read_text().splitlines()]
    cases[1] = cases[0].model_copy(update={"task_id": cases[1].task_id})
    path.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    reg["input_hashes"][str(path)] = digest(path)
    study.write_text(json.dumps(reg))
    with pytest.raises(ValueError, match="identical causal"):
        asyncio.run(run_task_quality_study(study))


@pytest.mark.parametrize("unknown_last_request", [False, True])
def test_batch_cost_includes_completed_invalid_and_unanswered_judge_calls(
    study: Path,
    monkeypatch: pytest.MonkeyPatch,
    unknown_last_request: bool,
) -> None:
    async def fake_call(config: Any, directory: Path, messages: list[dict[str, str]]) -> Any:
        directory.mkdir()
        payload = json.loads(messages[1]["content"])
        index = int(payload["base_commit"], 16)
        request = {"messages": messages}
        with gzip.open(directory / "requests.jsonl.gz", "wt") as stream:
            stream.write(json.dumps({"index": 0, "request": request}) + "\n")
        if unknown_last_request and index == 2:
            raise TimeoutError("Synthetic request has no response or known usage")
        usage = {
            "prompt_tokens": 10 + index,
            "completion_tokens": 20 + index,
            "completion_tokens_details": {"reasoning_tokens": 7},
        }
        row = {
            "index": 0,
            "request": request,
            "status_code": 200,
            "wall_s": 1.0,
            "response": {
                "id": f"synthetic-response-{index}",
                "usage": usage,
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            },
        }
        with gzip.open(directory / "provider.jsonl.gz", "wt") as stream:
            stream.write(json.dumps(row) + "\n")
        return "{}", {"usage_complete": True}

    monkeypatch.setattr("gemma4_agent.trajectories.task_quality.structured_call", fake_call)
    report = asyncio.run(run_task_quality_study(study))
    cost = report["cost"]
    responses = 2 if unknown_last_request else 3
    assert report["statuses"] == {"technical_failure": 3}
    assert report["task_semantics_passed"] == 0
    assert cost["observed_calls"] == responses
    assert cost["calls_with_usage"] == responses
    assert cost["prompt_tokens_known"] == sum(10 + i for i in range(responses))
    assert cost["completion_tokens_known"] == sum(20 + i for i in range(responses))
    assert cost["reasoning_tokens_known"] == 7 * responses
    assert cost["complete_cost"] is not unknown_last_request
    assert len(cost["unfinished_requests"]) == int(unknown_last_request)
    assert report["training_qualified"] is False
