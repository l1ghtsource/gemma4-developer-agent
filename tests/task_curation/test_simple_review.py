import asyncio
import io
import json
import tarfile
from copy import deepcopy
from typing import Any

import httpx
import jsonschema
import pytest

from gemma4_agent.task_curation.contracts import sha_file
from gemma4_agent.task_curation.patches import validated_test_patch
from gemma4_agent.task_curation.requests import call as actual_call
from gemma4_agent.task_curation.requests import request_body
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.task_curation.simple_review import SimpleReview, simple_messages, simple_schema
from gemma4_agent.trajectories.contracts import CollectionConfig


@pytest.fixture
def config():
    return CollectionConfig(
        docker_host="unused",
        gemma_tokenizer="unused",
        teacher_tokenizer="unused",
        teacher_protocol="deepseek_vllm",
        model="deepseek-v4.1-flash-local",
        structured_output="json_schema",
        teacher_encoding_path="unused",
        teacher_encoding_sha256="a" * 64,
        planner_output_tokens=65536,
        teacher_context_tokens=131072,
    )


@pytest.fixture
def source(tmp_path):
    base = "def label():\n    return None\n"
    tests = {
        "tests/test_label.py": "from label import label\n\ndef test_label():\n    assert label()\n"
    }
    task = {
        "repo": "synthetic/simple",
        "base_commit": "a" * 40,
        "problem_statement": "label() must return the string 'ok'.\n",
        "patch": "--- a/label.py\n+++ b/label.py\n@@ -1,2 +1,2 @@\n def label():\n-    return None\n+    return 'ok'\n",
        "test_patch": validated_test_patch(tests, {}),
        "FAIL_TO_PASS": ["old-label"],
        "PASS_TO_PASS": ["old-regression"],
    }
    snapshot = tmp_path / "base.tgz"
    with tarfile.open(snapshot, "w:gz") as archive:
        data = base.encode()
        member = tarfile.TarInfo("label.py")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    return (
        {
            "task_id": "synthetic-simple",
            "task": task,
            "provenance": {},
            "snapshot": str(snapshot),
            "snapshot_sha256": sha_file(snapshot),
        },
        tests,
        {"label.py": base},
    )


@pytest.mark.parametrize("kind", ["test_review", "reference_review", "repair"])
def test_simple_source_boundaries_and_identical_wire_schema(source, config, kind):
    entry, files, bases = source
    original = deepcopy(entry["task"])
    original["problem_statement"] += "ORIGINAL_RECIPE\n"
    original["patch"] += "PRIVATE_REFERENCE_SENTINEL"
    current = deepcopy(entry["task"])
    reviews = {"secret": "PRIOR_VERDICT_SENTINEL"}
    message = simple_messages(
        kind,
        original,
        current,
        "policy",
        test_files=files,
        base_test_files={},
        base_production_files=bases,
        reviews=reviews,
    )
    payload = json.loads(message[1]["content"])
    body = request_body(config, message, kind, "simple_review_v1")
    assert body["response_format"]["json_schema"]["schema"] == payload["output_schema"]
    assert body["chat_template_kwargs"]["thinking"] is True
    assert body["max_tokens"] == 65536
    assert body["temperature"] == 0.6
    if kind == "test_review":
        assert "ORIGINAL_RECIPE" not in message[1]["content"]
        assert "PRIVATE_REFERENCE_SENTINEL" not in message[1]["content"]
        assert payload["current_test_files"] == files
    if kind == "reference_review":
        assert "current_test_files" not in payload
        assert "base_test_files" not in payload
        assert "test_patch" not in message[1]["content"]
    if kind != "repair":
        assert "PRIOR_VERDICT_SENTINEL" not in message[1]["content"]
        assert set(payload["output_schema"]["properties"]) == {"problems", "missing_context"}
    else:
        assert "PRIOR_VERDICT_SENTINEL" in message[1]["content"]
        assert (
            "".join(x[1] for x in payload["candidate_evidence"]["test_0"]["lines"])
            == files["tests/test_label.py"]
        )


@pytest.mark.parametrize(
    ("problems", "missing"),
    [([], []), (["Wrong type"], []), ([], ["Missing API"]), (["Wrong type"], ["Missing API"])],
)
def test_review_shape_has_no_cross_field_contradictions(problems, missing):
    answer = {"problems": problems, "missing_context": missing}
    jsonschema.validate(answer, simple_schema("test_review", {}))
    assert SimpleReview.model_validate(answer).model_dump() == answer


@pytest.mark.parametrize(
    "boundary",
    [
        "pass",
        "gap",
        "hold",
        "repair",
        "two_repairs",
        "ref_gap",
        "ref_hold",
        "unknown",
        "length",
        "malformed",
        "duplicate",
        "bad_schema",
        "syntax",
        "unbound",
        "impossible",
        "no_change",
        "overflow",
        "wrong_snapshot",
    ],
)
def test_simple_full_sdk_route(source, config, tmp_path, monkeypatch, boundary):
    entry, _, _ = source
    seen = []
    test_calls = 0
    repair_calls = 0
    max_repairs = (
        2
        if boundary == "two_repairs"
        else int(boundary in {"repair", "syntax", "unbound", "impossible", "no_change"})
    )

    def respond(request):
        nonlocal test_calls, repair_calls
        body = json.loads(request.content)
        kind = body["response_format"]["json_schema"]["name"].removeprefix("task_curation_")
        payload = json.loads(body["messages"][1]["content"])
        seen.append(kind)
        assert body["temperature"] == 0.6
        assert body["max_tokens"] == 65536
        assert body["chat_template_kwargs"]["thinking"] is True
        answer: dict[str, Any] = {"problems": [], "missing_context": []}
        if kind == "test_review":
            test_calls += 1
            assert "production_patch" not in payload
            assert "problems_to_fix" not in payload
            if boundary == "gap" or (max_repairs and test_calls <= max_repairs):
                answer["problems"] = ["The test accepts non-string results"]
            if boundary == "hold":
                answer["missing_context"] = ["Essential public behavior absent"]
            if boundary == "unknown":
                raise httpx.ReadTimeout("synthetic", request=request)
        if kind == "reference_review":
            assert "problems_to_fix" not in payload
            assert "current_test_files" not in payload
            if boundary == "ref_gap":
                answer["problems"] = ["Lost original atomicity guarantee"]
            if boundary == "ref_hold":
                answer["missing_context"] = ["Missing necessary reference source"]
        if kind == "repair":
            repair_calls += 1
            assert payload["problems_to_fix"]["test_review"]["problems"]
            replacement = ["    assert isinstance(label(), str)", "    assert label() == 'ok'"]
            if boundary == "syntax":
                replacement = ["    assert (:"]
            if boundary == "unbound":
                replacement = ["    assert missing_name() == 'ok'"]
            answer = {
                "explanation": "Fix only required result assertions",
                "possible": boundary != "impossible",
                "issue_replacement": None,
                "test_edits": [
                    {
                        "reason": "Required type and value",
                        "path": "tests/test_label.py",
                        "start_line": 4,
                        "end_line": 4,
                        "new_lines": replacement,
                    }
                ],
            }
            if boundary == "no_change":
                answer["test_edits"] = []
            if boundary == "two_repairs" and repair_calls == 2:
                answer["test_edits"][0].update(
                    start_line=5,
                    end_line=5,
                    new_lines=["    assert label() == 'ok', 'required value'"],
                )
        jsonschema.validate(answer, body["response_format"]["json_schema"]["schema"])
        content = json.dumps(answer)
        if boundary == "malformed":
            content = "{"
        if boundary == "duplicate":
            content = '{"problems":[],"problems":[],"missing_context":[]}'
        if boundary == "bad_schema":
            content = '{"problems":[],"missing_context":[],"pass":true}'
        truncated = boundary == "length"
        return httpx.Response(
            200,
            json={
                "id": f"simple-{len(seen)}",
                "choices": [
                    {
                        "finish_reason": "length" if truncated else "stop",
                        "message": {
                            "role": "assistant",
                            "content": None if truncated else content,
                            "reasoning": "synthetic",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 65536 if truncated else 100,
                    "completion_tokens_details": {"reasoning_tokens": 65536 if truncated else 25},
                },
            },
        )

    async def captured(config, directory, request, kind, **kwargs):
        return await actual_call(
            config,
            directory,
            request,
            kind,
            **kwargs,
            transport=httpx.MockTransport(respond),
            count_tokens=lambda body: 100,
        )

    monkeypatch.setattr("gemma4_agent.task_curation.requests.call", captured)
    monkeypatch.setattr("gemma4_agent.task_curation.requests.tokenizer_for", lambda path: object())
    monkeypatch.setattr(
        "gemma4_agent.task_curation.simple_runner.teacher_request_tokens",
        lambda config, tokenizer, body: (
            120000
            if boundary == "overflow"
            and body["response_format"]["json_schema"]["name"].endswith("reference_review")
            else 100
        ),
    )
    if boundary == "wrong_snapshot":
        entry["snapshot_sha256"] = "0" * 64
    result = asyncio.run(
        curate_one(
            entry,
            tmp_path / "task",
            config,
            {k: k for k in ["test_review", "reference_review", "repair"]},
            max_repairs,
            "simple_review_v1",
        )
    )
    expected = {
        "pass": "accepted_original",
        "gap": "semantic_rejected",
        "ref_gap": "semantic_rejected",
        "hold": "issue_context_insufficient",
        "ref_hold": "issue_context_insufficient",
        "repair": "accepted_repaired",
        "two_repairs": "accepted_repaired",
        "impossible": "repair_not_possible",
        "no_change": "repair_no_change",
    }
    assert result["status"] == expected.get(boundary, "technical_failure")
    assert result["cost"]["requests"] == len(seen)
    assert result["cost"]["unknown"] == int(boundary == "unknown")
    assert result["cost"]["known_costed"] == len(seen) - int(boundary == "unknown")
    assert len(seen) <= 2 + 3 * max_repairs
    assert result["native_revalidated"] is False
    assert result["training_qualified"] is False
    if boundary in {"overflow", "wrong_snapshot"}:
        assert not seen
    if boundary in {"repair", "two_repairs"}:
        assert len(seen) == 2 + 3 * max_repairs
        assert "FAIL_TO_PASS" not in result["final_task"]
        assert "PASS_TO_PASS" not in result["final_task"]
        assert result["original_transition_labels"]["FAIL_TO_PASS"] == ["old-label"]
        assert result["final_task"]["patch"] == entry["task"]["patch"]
        assert (tmp_path / "task/repair-static-1.json").exists()
    if boundary in {"syntax", "unbound"}:
        assert len(seen) == 3
    if boundary == "length":
        assert result["cost"]["completion_tokens"] == 65536
    assert (tmp_path / "task/result.json").exists()
