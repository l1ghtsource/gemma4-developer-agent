import asyncio
import io
import json
import tarfile

import httpx
import pytest

from gemma4_agent.task_curation.contracts import sha_file
from gemma4_agent.task_curation.requests import call as actual_call
from gemma4_agent.task_curation.requests import request_body
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.task_curation.simple_review import simple_messages


@pytest.mark.parametrize("teacher", ["glm_vllm", "deepseek_vllm"])
@pytest.mark.parametrize("kind", ["test_review", "reference_review", "repair"])
def test_practical_model_options_and_source_isolation(source, config, teacher, kind):
    entry, files, bases = source
    cfg = config.model_copy(
        update={
            "teacher_protocol": teacher,
            "model": "glm-5-3-flash" if teacher == "glm_vllm" else config.model,
        }
    )
    original = entry["task"] | {
        "problem_statement": "ORIGINAL_RECIPE",
        "patch": "PRIVATE_REFERENCE",
    }
    messages = simple_messages(
        kind,
        original,
        entry["task"],
        "policy",
        test_files=files,
        base_test_files={},
        base_production_files=bases,
        project_metadata={"pyproject.toml": '[project]\nrequires-python=" >=3.13"\n'},
        reviews={"secret": "OLD_REVIEW"},
    )
    body = request_body(cfg, messages, kind, "practical_review_v1")
    assert body["temperature"] == 1
    assert body["top_p"] == 0.95
    assert body["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert body["max_tokens"] == 65536
    payload = json.loads(messages[1]["content"])
    assert body["response_format"]["json_schema"]["schema"] == payload["output_schema"]
    if kind == "test_review":
        assert "PRIVATE_REFERENCE" not in messages[1]["content"]
        assert "ORIGINAL_RECIPE" not in messages[1]["content"]
    if kind == "reference_review":
        assert "current_test_files" not in payload
    if kind != "repair":
        assert "OLD_REVIEW" not in messages[1]["content"]


@pytest.mark.parametrize("metadata_kind", ["regular", "symlink", "duplicate", "absent"])
def test_metadata_read_without_task_execution_and_no_silent_unsafe_skip(
    source, config, tmp_path, monkeypatch, metadata_kind
):
    entry, _, _ = source
    snapshot = tmp_path / "with-metadata.tar"
    with tarfile.open(entry["snapshot"]) as old, tarfile.open(snapshot, "w") as new:
        for member in old:
            new.addfile(member, old.extractfile(member))
        if metadata_kind != "absent":
            for _ in range(2 if metadata_kind == "duplicate" else 1):
                member = tarfile.TarInfo("setup.py")
                data = b'raise RuntimeError("MUST_NOT_EXECUTE")\n'
                if metadata_kind == "symlink":
                    member.type = tarfile.SYMTYPE
                    member.linkname = "/etc/passwd"
                    new.addfile(member)
                else:
                    member.size = len(data)
                    new.addfile(member, io.BytesIO(data))
    entry = entry | {"snapshot": str(snapshot), "snapshot_sha256": sha_file(snapshot)}
    cfg = config.model_copy(update={"teacher_protocol": "glm_vllm", "model": "glm-5-3-flash"})
    seen = []

    def respond(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        seen.append(body)
        assert body["model"] == "glm-5-3-flash"
        assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
        assert body["temperature"] == 1
        assert body["top_p"] == 0.95
        assert ("setup.py" in payload["base_project_metadata"]) == (metadata_kind == "regular")
        return httpx.Response(
            200,
            json={
                "id": f"glm-{len(seen)}",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"problems":[],"missing_context":[]}',
                            "reasoning": "synthetic",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "completion_tokens_details": {"reasoning_tokens": 20},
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
        "gemma4_agent.task_curation.simple_runner.teacher_request_tokens", lambda *args: 100
    )
    result = asyncio.run(
        curate_one(
            entry,
            tmp_path / "out",
            cfg,
            {k: k for k in ["test_review", "reference_review", "repair"]},
            0,
            "practical_review_v1",
        )
    )
    assert result["status"] == (
        "technical_failure" if metadata_kind in {"duplicate", "symlink"} else "accepted_original"
    )
    assert len(seen) == (0 if metadata_kind in {"duplicate", "symlink"} else 2)
    assert result["cost"]["requests"] == len(seen)
