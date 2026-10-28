import asyncio
import io
import json
import tarfile
from pathlib import Path

import httpx
import pytest

from gemma4_agent.task_curation import runner, tool_requests
from gemma4_agent.task_curation.contracts import identity, sha_file
from gemma4_agent.task_curation.patches import validated_test_patch
from gemma4_agent.task_curation.repository_runner import curate_repository
from gemma4_agent.task_curation.repository_session import RepositoryLimits

GOOD = {"problems": [], "missing_context": []}
POLICIES = {
    "test_review": "TEST_POLICY",
    "reference_review": "REF_POLICY",
    "repair": "REPAIR_POLICY",
}
TEST = "tests/test_label.py"


def action(name, **arguments):
    return name, arguments


def read(path, version="current"):
    return action("read_file", path=path, version=version)


@pytest.fixture
def repository_entry(tmp_path):
    files = {
        "label.py": "def label():\n    return None\n",
        "tests/conftest.py": "import pytest\n@pytest.fixture\ndef expected_label():\n    return 'ok'\n",
        "setup.py": "raise RuntimeError('MUST NEVER EXECUTE REPOSITORY')\n",
    }
    path = tmp_path / "repo.tgz"
    with tarfile.open(path, "w:gz") as archive:
        for name, text in files.items():
            member = tarfile.TarInfo(name)
            data = text.encode()
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    test = "from label import label\n\ndef test_label(expected_label):\n    assert label\n"
    return {
        "task_id": "repository-fixture",
        "snapshot": str(path),
        "snapshot_sha256": sha_file(path),
        "provenance": {"source": "synthetic"},
        "task": {
            "problem_statement": "label() returns the string 'ok'.",
            "patch": "--- a/label.py\n+++ b/label.py\n@@ -1,2 +1,2 @@\n def label():\n-    return None\n+    return 'ok'  # PRIVATE_REFERENCE\n",
            "test_patch": validated_test_patch({TEST: test}, {}),
            "FAIL_TO_PASS": ["historical"],
            "PASS_TO_PASS": ["historical"],
        },
    }


@pytest.fixture
def native(monkeypatch):
    real_call = tool_requests.call
    bodies = []
    scripts = {}
    failures = {}
    counts = {}

    async def invoke(config, directory, messages, tools):
        stage, turn = directory.name.rsplit("-call-", 1)
        turn = int(turn)

        def respond(request):
            body = json.loads(request.content)
            bodies.append((stage, body))
            failure = failures.get(stage)
            if failure == "timeout":
                raise httpx.ReadTimeout("synthetic timeout", request=request)
            entries = scripts[stage][turn]
            calls = [
                {
                    "id": f"{stage}-{turn}-{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
                for i, (name, args) in enumerate(entries)
            ]
            return httpx.Response(
                200,
                json={
                    "id": f"response-{stage}-{turn}",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "length" if failure == "length" else "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": "exact native reasoning",
                                "tool_calls": calls,
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "completion_tokens_details": {"reasoning_tokens": 5},
                    },
                },
            )

        return await real_call(
            config,
            directory,
            messages,
            tools,
            transport=httpx.MockTransport(respond),
            count_tokens=lambda body: counts.get(stage, 100),
        )

    monkeypatch.setattr(tool_requests, "call", invoke)
    return scripts, bodies, failures, counts


def normal_scripts(scripts, version=0, review=None):
    scripts[f"test_review-{version}"] = [
        [action("search_text", query="expected_label")],
        [read(TEST), read("tests/conftest.py")],
        [action("submit_review", **(review or GOOD))],
    ]
    scripts[f"reference_review-{version}"] = [
        [read("label.py", "base"), read("label.py")],
        [action("submit_review", **GOOD)],
    ]


def run(entry, tmp_path, config, *, rounds=0, calls=12, tool_limit=48):
    return asyncio.run(
        curate_repository(
            entry,
            tmp_path / "out",
            config,
            POLICIES,
            rounds,
            RepositoryLimits(max_model_calls=calls, max_tool_calls=tool_limit),
        )
    )


def test_full_http_lookup_route_costs_isolation_and_native_history(
    repository_entry, tmp_path, config, native
):
    scripts, bodies, _, _ = native
    normal_scripts(scripts)
    result = run(repository_entry, tmp_path, config)
    assert result["status"] == "accepted_original"
    assert result["cost"]["requests"] == result["cost"]["known_costed"] == 5
    assert result["cost"]["completion_tokens"] == 100
    assert result["cost"]["reported_reasoning_tokens_included_in_completion"] == 25
    assert result["cost"]["cost_complete"]
    test_bodies = [body for stage, body in bodies if stage.startswith("test_review")]
    assert "PRIVATE_REFERENCE" not in json.dumps(test_bodies)
    assert "def expected_label" in json.dumps(test_bodies[-1])
    assert "exact native reasoning" in json.dumps(test_bodies[-1])
    for _, body in bodies:
        assert body["max_tokens"] == 65536
        assert body["tool_choice"] == "required"
        assert "response_format" not in body
    assert not result["native_revalidated"]
    assert not result["training_qualified"]


def test_repair_round_trip_has_fresh_source_only_review(repository_entry, tmp_path, config, native):
    scripts, bodies, _, _ = native
    normal_scripts(
        scripts,
        review={
            "problems": ["OLD_FINDING: function object does not check the result"],
            "missing_context": [],
        },
    )
    scripts["repair-1"] = [
        [read(TEST), read("tests/conftest.py")],
        [
            action(
                "submit_repair",
                explanation="OLD_RATIONALE",
                possible=True,
                issue_replacement=None,
                test_edits=[
                    {
                        "reason": "Assert returned value",
                        "path": TEST,
                        "start_line": 4,
                        "end_line": 4,
                        "new_lines": ["    assert label() == expected_label"],
                    }
                ],
            )
        ],
    ]
    normal_scripts(scripts, 1)
    before = identity(repository_entry)
    result = run(repository_entry, tmp_path, config, rounds=1)
    assert result["status"] == "accepted_repaired"
    assert identity(repository_entry) == before
    assert result["final_task"]["patch"] == repository_entry["task"]["patch"]
    assert "FAIL_TO_PASS" not in result["final_task"]
    assert result["original_transition_labels"]["FAIL_TO_PASS"] == ["historical"]
    fresh = json.dumps(
        [body for stage, body in bodies if stage in {"test_review-1", "reference_review-1"}]
    )
    assert "OLD_FINDING" not in fresh
    assert "OLD_RATIONALE" not in fresh
    assert "assert label() == expected_label" in fresh
    assert (tmp_path / "out" / "repair-static-1.json").exists()
    assert result["cost"]["requests"] == 12


def test_wrong_path_and_premature_submit_are_recoverable_tool_observations(
    repository_entry, tmp_path, config, native
):
    scripts, bodies, _, _ = native
    normal_scripts(scripts)
    scripts["test_review-0"] = [
        [read("missing.py")],
        [action("submit_review", **GOOD)],
        [read(TEST)],
        [action("submit_review", **GOOD)],
    ]
    result = run(repository_entry, tmp_path, config)
    assert result["status"] == "accepted_original"
    assert "Read complete required files" in json.dumps(bodies)
    assert "Path does not exist" in json.dumps(bodies)


def test_external_context_requires_lookup_then_remains_distinct(
    repository_entry, tmp_path, config, native
):
    scripts, bodies, _, _ = native
    normal_scripts(scripts)
    gap = {"problems": [], "missing_context": ["Essential external service contract is absent"]}
    scripts["test_review-0"] = [
        [read(TEST)],
        [action("submit_review", **gap)],
        [action("search_text", query="external_contract")],
        [action("submit_review", **gap)],
    ]
    result = run(repository_entry, tmp_path, config)
    assert result["status"] == "needs_external_context"
    assert "Search the repository" in json.dumps(bodies)
    assert "final_task" not in result


@pytest.mark.parametrize("budget", ["model", "tool", "context"])
def test_budget_exhaustion_is_not_a_task_rejection(
    repository_entry, tmp_path, config, native, budget
):
    scripts, _, _, counts = native
    normal_scripts(scripts)
    if budget == "context":
        counts["test_review-0"] = 120000
    result = run(
        repository_entry,
        tmp_path,
        config,
        calls=1 if budget == "model" else 12,
        tool_limit=1 if budget == "tool" else 48,
    )
    assert result["status"] == "review_budget_exhausted"
    assert not result["judge_passed"]
    assert "final_task" not in result
    assert result["cost"]["requests"] == {"model": 1, "tool": 2, "context": 0}[budget]


@pytest.mark.parametrize(
    ("failure", "code", "known", "unknown"),
    [("length", "output_truncated", 1, 0), ("timeout", "request_timeout", 0, 1)],
)
def test_provider_failure_keeps_cost_and_does_not_retry(
    repository_entry, tmp_path, config, native, failure, code, known, unknown
):
    scripts, bodies, failures, _ = native
    normal_scripts(scripts)
    failures["test_review-0"] = failure
    result = run(repository_entry, tmp_path, config)
    assert result["status"] == "technical_failure"
    assert result["technical_failure"]["code"] == code
    assert len(bodies) == 1
    assert result["cost"]["known_costed"] == known
    assert result["cost"]["unknown"] == unknown


def test_malformed_final_is_not_repaired_or_admitted(repository_entry, tmp_path, config, native):
    scripts, bodies, _, _ = native
    scripts["test_review-0"] = [[action("submit_review", unexpected="invalid")]]
    result = run(repository_entry, tmp_path, config)
    assert result["status"] == "technical_failure"
    assert len(bodies) == 1
    assert "final_task" not in result


def test_changed_snapshot_is_input_failure_before_http(repository_entry, tmp_path, config, native):
    _, bodies, _, _ = native
    Path(repository_entry["snapshot"]).write_bytes(b"changed")
    result = run(repository_entry, tmp_path, config)
    assert result["status"] == "input_unsupported"
    assert not bodies


@pytest.mark.parametrize(
    ("path", "line", "replacement", "code"),
    [
        ("label.py", 2, "    return 'changed production'", "repair_output_bounds"),
        (TEST, 4, "    assert undefined_new_name", "repair_unresolved_global"),
        (TEST, 4, "    assert (", "repair_python_syntax"),
    ],
)
def test_invalid_repairs_are_saved_but_never_admitted(
    repository_entry, tmp_path, config, native, path, line, replacement, code
):
    scripts, bodies, _, _ = native
    normal_scripts(scripts, review={"problems": ["Fix assertion"], "missing_context": []})
    scripts["repair-1"] = [
        [read(path)],
        [
            action(
                "submit_repair",
                explanation="Proposed edit",
                possible=True,
                issue_replacement=None,
                test_edits=[
                    {
                        "reason": "Fix assertion",
                        "path": path,
                        "start_line": line,
                        "end_line": line,
                        "new_lines": [replacement],
                    }
                ],
            )
        ],
    ]
    result = run(repository_entry, tmp_path, config, rounds=1)
    assert result["status"] == "technical_failure"
    assert result["technical_failure"]["code"] == code
    assert "final_task" not in result
    assert (tmp_path / "out" / "repair-proposal-1.json").exists()
    assert not any(stage.endswith("review-1") for stage, _ in bodies)


@pytest.mark.parametrize("valid_bound", [True, False])
def test_registered_cli_route_enforces_call_bound_before_http(
    repository_entry, tmp_path, config, native, valid_bound
):
    scripts, bodies, _, _ = native
    normal_scripts(scripts)
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text(json.dumps(repository_entry) + "\n")
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json())
    registration = {
        "scope": "task_issue_test_curation_v1",
        "protocol": "repository_review_v1",
        "output": str(tmp_path / "cli-out"),
        "candidates": str(candidates),
        "config": str(config_path),
        "task_ids": [repository_entry["task_id"]],
        "workers": 1,
        "repair_rounds": 0,
        "repository_limits": {"max_model_calls": 6, "max_tool_calls": 24},
        "max_model_requests": 12 if valid_bound else 1,
        "input_hashes": {
            str(candidates): sha_file(candidates),
            str(config_path): sha_file(config_path),
        },
    }
    for kind, policy in POLICIES.items():
        path = tmp_path / f"{kind}.md"
        path.write_text(policy)
        registration[kind + "_policy"] = str(path)
    registered = tmp_path / "registration.json"
    registered.write_text(json.dumps(registration))
    if valid_bound:
        result = asyncio.run(runner.run(registered))
        assert result["counts"] == {"accepted_original": 1}
        assert result["all_inputs_unchanged"]
        assert result["cost"]["requests"] == 5
    else:
        with pytest.raises(ValueError, match="global call bound"):
            asyncio.run(runner.run(registered))
        assert not bodies
