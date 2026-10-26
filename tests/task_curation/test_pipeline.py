import asyncio
import io
import json
import tarfile

import httpx
import pytest

from gemma4_agent.task_curation.catalog import deduplicate, pr_key
from gemma4_agent.task_curation.contracts import (
    Repair,
    Verdict,
    audit_verdict,
    parse_object,
)
from gemma4_agent.task_curation.contracts import (
    TestEdit as Edit,
)
from gemma4_agent.task_curation.patches import apply_patch, derive_repair, read_bases
from gemma4_agent.task_curation.requests import call, messages, wire_schema
from gemma4_agent.task_curation.runner import curate_one
from gemma4_agent.trajectories.contracts import CollectionConfig


@pytest.fixture
def task():
    return {
        "instance_id": "owner__repo-1",
        "repo": "owner/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Return zero for empty input.",
        "patch": "fix implementation",
        "test_patch": "diff --git a/tests/test_x.py b/tests/test_x.py\nnew file mode 100644\n--- /dev/null\n+++ b/tests/test_x.py\n@@ -0,0 +1,2 @@\n+def test_empty():\n+    assert size([]) == 0\n",
    }


@pytest.fixture
def verdict(task):
    check = {
        "status": "pass",
        "reason": "Observed specification is enforced.",
        "issue_quote": "Return zero",
        "test_quote": "assert size([]) == 0",
    }
    return {
        **{
            k: dict(check)
            for k in [
                "no_solution_disclosure",
                "tests_match_issue",
                "reference_patch_matches_issue",
                "original_requirements_preserved",
            ]
        },
        "requested_behaviors": ["Empty input returns zero"],
        "unsupported_test_requirements": [],
    }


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
        planner_output_tokens=2048,
    )


@pytest.mark.parametrize("text", ['{"x":1,"x":2}', '{"x":NaN}', "[]", '{"x":1} extra'])
def test_reject_invalid_json(text):
    with pytest.raises(
        ValueError,
        match=r"Duplicate|Nonfinite|Expected|Extra data|Unsafe|outside|Uncosted|exceeded|truncated",
    ):
        parse_object(text)


def test_verdict_quote_binding(task, verdict):
    assert audit_verdict(
        Verdict.model_validate(verdict), task["problem_statement"], task["test_patch"]
    )
    verdict["tests_match_issue"]["test_quote"] = "not in source"
    with pytest.raises(ValueError, match="Test citation"):
        audit_verdict(
            Verdict.model_validate(verdict), task["problem_statement"], task["test_patch"]
        )


def test_uncertain_is_not_pass(task, verdict):
    verdict["tests_match_issue"]["status"] = "uncertain"
    assert not audit_verdict(
        Verdict.model_validate(verdict), task["problem_statement"], task["test_patch"]
    )


def test_repair_builds_applicable_patch(task):
    repair = Repair(
        possible=True,
        issue_replacement=None,
        explanation="Remove extra case",
        test_edits=[
            Edit(
                **{
                    "path": "tests/test_x.py",
                    "old": "size([])",
                    "new": "size(())",
                    "reason": "Align input",
                }
            )
        ],
    )
    issue, patch, _ = derive_repair(task["problem_statement"], task["test_patch"], {}, repair)
    assert issue == task["problem_statement"]
    assert (
        apply_patch(patch, {})["tests/test_x.py"] == "def test_empty():\n    assert size(()) == 0\n"
    )


@pytest.mark.parametrize("path", ["../escape", "/tmp/escape", "src/main.py", ".git/config"])
def test_repair_cannot_edit_outside_original_test_paths(task, path):
    repair = Repair(
        possible=True,
        issue_replacement=None,
        explanation="edit",
        test_edits=[Edit(path=path, old="size([])", new="size(())", reason="edit")],
    )
    with pytest.raises(
        ValueError,
        match=r"Duplicate|Nonfinite|Expected|Extra data|Unsafe|outside|Uncosted|exceeded|truncated",
    ):
        derive_repair(task["problem_statement"], task["test_patch"], {}, repair)


def test_repair_cannot_erase_regression(task):
    repair = Repair(
        possible=True,
        issue_replacement=None,
        explanation="bad",
        test_edits=[
            Edit(
                **{
                    "path": "tests/test_x.py",
                    "old": "def test_empty():\n    assert size([]) == 0\n",
                    "new": "",
                    "reason": "bad",
                }
            )
        ],
    )
    with pytest.raises(ValueError, match="erased"):
        derive_repair(task["problem_statement"], task["test_patch"], {}, repair)


def test_wrong_base_refused():
    patch = "--- a/test.py\n+++ b/test.py\n@@ -1 +1 @@\n-old\n+new\n"
    with pytest.raises(ValueError, match="frozen base"):
        apply_patch(patch, {"test.py": "wrong\n"})


def test_archive_does_not_follow_symlink(tmp_path):
    path = tmp_path / "base.tgz"
    with tarfile.open(path, "w:gz") as archive:
        item = tarfile.TarInfo("test.py")
        item.type = tarfile.SYMTYPE
        item.linkname = "/etc/passwd"
        archive.addfile(item)
    with pytest.raises(ValueError, match="nonregular"):
        read_bases(path, ["test.py"])


def test_archive_reads_only_requested_regular_source(tmp_path):
    path = tmp_path / "base.tgz"
    with tarfile.open(path, "w:gz") as archive:
        item = tarfile.TarInfo("./test.py")
        content = b"assert True\n"
        item.size = len(content)
        archive.addfile(item, io.BytesIO(content))
    assert read_bases(path, ["test.py"]) == {"test.py": "assert True\n"}


def test_dedup_protected_component(task):
    entries = [
        {"task_id": "own", "task": task, "provenance": {}, "exclusion": None},
        {
            "task_id": "other",
            "task": {**task, "instance_id": "r_owner__repo-1"},
            "provenance": {},
            "exclusion": "protected",
        },
    ]
    kept, report = deduplicate(entries)
    assert not kept
    assert len(report[0]["components"]) == 1
    assert report[0]["components"][0]["exclusions"] == ["protected"]


def test_dedup_does_not_merge_tiny_equal_changes_across_repositories(task):
    entries = [
        {"task_id": str(i), "task": {**task, "repo": repo}, "provenance": {}}
        for i, repo in enumerate(["one/repo", "two/other"])
    ]
    assert len(deduplicate(entries)[0]) == 2
    assert pr_key(task) == "owner/repo:pr:1"


def test_rejudge_is_blind_to_previous_verdict(task):
    request = messages(
        "judge", task, {**task, "problem_statement": "Revised"}, "policy", verdict={"pass": True}
    )
    payload = json.loads(request[1]["content"])
    assert payload["original_issue"] == task["problem_statement"]
    assert payload["candidate_issue"] == "Revised"
    assert "judge_verdict" not in payload
    assert wire_schema("judge")["additionalProperties"] is False


@pytest.mark.parametrize(
    ("finish", "usage", "success"),
    [
        ("stop", {"prompt_tokens": 20, "completion_tokens": 30}, True),
        ("length", {"prompt_tokens": 20, "completion_tokens": 30}, False),
        ("stop", None, False),
        ("stop", {"prompt_tokens": 20, "completion_tokens": 2049}, False),
    ],
)
def test_provider_boundaries(tmp_path, config, task, verdict, finish, usage, success):
    def respond(request):
        body = json.loads(request.content)
        assert body["max_tokens"] == 2048
        assert body["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "id": "response-1",
                "usage": usage,
                "choices": [{"finish_reason": finish, "message": {"content": json.dumps(verdict)}}],
            },
        )

    coro = call(
        config,
        tmp_path / "call",
        messages("judge", task, task, "policy"),
        "judge",
        transport=httpx.MockTransport(respond),
        count_tokens=lambda _: 100,
    )
    if success:
        assert json.loads(asyncio.run(coro)) == verdict
    else:
        with pytest.raises(
            ValueError,
            match=r"Duplicate|Nonfinite|Expected|Extra data|Unsafe|outside|Uncosted|exceeded|truncated",
        ):
            asyncio.run(coro)
    assert (tmp_path / "call/provider.jsonl.gz").exists()
    assert (tmp_path / "call/usage.json").exists()


def test_full_repair_rejudge_route(tmp_path, monkeypatch, config, task, verdict):
    failed = {
        **verdict,
        "no_solution_disclosure": {**verdict["no_solution_disclosure"], "status": "fail"},
    }
    repaired = {**verdict}
    calls = []
    answers = [
        failed,
        {
            "possible": True,
            "issue_replacement": "Return zero for empty input. Preserve types.",
            "test_edits": [],
            "explanation": "Remove recipe",
        },
        repaired,
    ]

    async def fake_call(config, directory, request, kind, *, protocol="quoted_thinking_v1"):
        assert protocol == "quoted_thinking_v1"
        calls.append((kind, json.loads(request[1]["content"])))
        return json.dumps(answers.pop(0))

    monkeypatch.setattr("gemma4_agent.task_curation.runner.requests.call", fake_call)
    result = asyncio.run(
        curate_one(
            {"task_id": "a", "task": task, "provenance": {}},
            tmp_path / "task",
            config,
            {"judge": "judge", "repair": "repair"},
            2,
        )
    )
    assert result["status"] == "accepted_repaired"
    assert result["final_task"]["patch"] == task["patch"]
    assert result["training_qualified"] is False
    assert [kind for kind, _ in calls] == ["judge", "repair", "judge"]
    assert "judge_verdict" not in calls[-1][1]
    assert (tmp_path / "task/candidate-0.json").exists()


def test_technical_judge_failure_does_not_trigger_repair(tmp_path, monkeypatch, config, task):
    async def fake_call(*args, **kwargs):
        return "invalid json"

    monkeypatch.setattr("gemma4_agent.task_curation.runner.requests.call", fake_call)
    result = asyncio.run(
        curate_one(
            {"task_id": "a", "task": task, "provenance": {}},
            tmp_path / "task",
            config,
            {"judge": "judge", "repair": "repair"},
            2,
        )
    )
    assert result["status"] == "technical_failure"
    assert result["repaired"] is False
    assert result["judge_passed"] is False


def test_no_newline_is_preserved_in_exact_patch():
    patch = "--- a/test_x.py\n+++ b/test_x.py\n@@ -1 +1 @@\n-assert False\n\\ No newline at end of file\n+assert True\n\\ No newline at end of file\n"
    assert apply_patch(patch, {"test_x.py": "assert False"}) == {"test_x.py": "assert True"}
    with pytest.raises(ValueError, match="frozen base"):
        apply_patch(patch, {"test_x.py": "assert False\n"})


def test_cost_accounts_unknown_and_uncosted(tmp_path):
    import gzip

    from gemma4_agent.task_curation.costs import saved_cost

    stage = tmp_path / "judge-0"
    stage.mkdir()
    with gzip.open(stage / "requests.jsonl.gz", "wt") as stream:
        stream.write("{}\n{}\n{}\n")
    with gzip.open(stage / "provider.jsonl.gz", "wt") as stream:
        stream.write(
            json.dumps(
                {
                    "status_code": 200,
                    "response": {
                        "id": "known",
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "completion_tokens_details": {"reasoning_tokens": 3},
                        },
                    },
                }
            )
            + "\n"
        )
        stream.write(json.dumps({"status_code": 200, "response": {"id": "uncosted"}}) + "\n")
    cost = saved_cost(tmp_path)
    assert cost["requests"] == 3
    assert cost["known_costed"] == 1
    assert cost["unknown"] == 1
    assert cost["uncosted"] == 1
    assert cost["completion_tokens"] == 5
    assert cost["reported_reasoning_tokens_included_in_completion"] == 3
    assert cost["cost_complete"] is False


def test_citation_binds_exact_supplied_file_without_joining_sources():
    check = {
        "status": "pass",
        "reason": "Both behaviors",
        "issue_quote": "first",
        "test_quote": "assert empty\nassert nonempty",
    }
    verdict = Verdict.model_validate(
        {
            **dict.fromkeys(
                [
                    "no_solution_disclosure",
                    "tests_match_issue",
                    "reference_patch_matches_issue",
                    "original_requirements_preserved",
                ],
                check,
            ),
            "requested_behaviors": ["first"],
            "unsupported_test_requirements": [],
        }
    )
    assert audit_verdict(
        verdict,
        "first",
        "+assert empty\n+assert nonempty",
        {"test.py": "assert empty\nassert nonempty"},
    )
    with pytest.raises(ValueError, match="Test citation"):
        audit_verdict(verdict, "first", "", {"a.py": "assert empty", "b.py": "assert nonempty"})


def test_jsonl_keeps_unicode_line_separators_inside_strings(tmp_path):
    from gemma4_agent.task_curation.contracts import read_jsonl

    rows = [{"issue": "a\u2028b\u2029c\x85d"}, {"issue": "next"}]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    assert read_jsonl(path) == rows
