import gzip
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from gemma4_agent.trajectories.audit import usage_cost
from gemma4_agent.trajectories.budgets import check_limits, tokens
from gemma4_agent.trajectories.cohort import revise_cohort, select_tasks
from gemma4_agent.trajectories.compression import compression_request, fit_request, parse_plan
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactAction,
    StudentLimits,
    digest,
    write_json,
)
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.report import collection_report
from gemma4_agent.trajectories.sandbox import execute_plan
from gemma4_agent.trajectories.verifier import accepted_tests, production_patch


class CountingTokenizer:
    def apply_chat_template(self, conversation: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        length = sum(len(json.dumps(row)) for row in conversation) + len(
            json.dumps(kwargs["tools"])
        )
        return [0] * (length + (10 if kwargs.get("add_generation_prompt") else 0))


def test_compression_cannot_supply_observations() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        parse_plan(
            json.dumps(
                {"steps": [{"tool_name": "submit_patch", "arguments": {}, "result": "PASS"}]}
            ),
            {"submit_patch"},
            StudentLimits(),
        )


@pytest.mark.parametrize(
    "names", [["unknown", "submit_patch"], ["submit_patch", "read_file"], ["read_file"]]
)
def test_compression_tool_contract(names: list[str]) -> None:
    text = json.dumps({"steps": [{"tool_name": name, "arguments": {}} for name in names]})
    with pytest.raises(ValueError, match=r"unsupported|terminate"):
        parse_plan(text, {"submit_patch", "read_file"}, StudentLimits())


def test_replay_regenerates_observations_and_keeps_order() -> None:
    state = {"value": "base"}

    def edit(value: str) -> dict[str, str]:
        state["value"] = value
        return {"status": "ok", "value": state["value"]}

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "issue"},
    ]
    observations, _ = execute_plan(
        [
            CompactAction(tool_name="edit", arguments={"value": "fixed"}),
            CompactAction(tool_name="submit_patch", arguments={}),
        ],
        {"edit": edit, "submit_patch": lambda: {"status": "ok", "patch": state["value"]}},
        messages,
    )
    assert observations[-1]["result"]["patch"] == "fixed"
    assert json.loads(messages[-1]["content"])["patch"] == "fixed"
    assert [row["role"] for row in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]


def test_replay_stops_on_failed_edit() -> None:
    submitted = []
    with pytest.raises(ValueError, match="failed"):
        execute_plan(
            [
                CompactAction(tool_name="edit", arguments={}),
                CompactAction(tool_name="submit_patch", arguments={}),
            ],
            {"edit": lambda: {"status": "error"}, "submit_patch": lambda: submitted.append(True)},
            [],
        )
    assert not submitted


def test_budget_counts_full_prefix_output_and_tool_time() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "s" * 2000},
        {"role": "user", "content": "task"},
    ]
    execute_plan(
        [CompactAction(tool_name="submit_patch", arguments={})],
        {"submit_patch": lambda: {"status": "ok"}},
        messages,
    )
    limits = StudentLimits(context_tokens=1024, generated_tokens=1, virtual_l4_seconds=2)
    result = check_limits(CountingTokenizer(), messages, [], limits, 3)
    assert not result["passed"]
    assert result["tool_calls"] == 1
    assert result["virtual_l4_s"] > 3
    assert any("context_tokens" in error for error in result["errors"])
    assert any("generated_tokens" in error for error in result["errors"])


def test_budget_rejects_orphan_observation() -> None:
    with pytest.raises(ValueError, match="preceding"):
        check_limits(
            CountingTokenizer(),
            [
                {"role": "system", "content": "s"},
                {"role": "tool", "tool_call_id": "fake", "content": "PASS"},
            ],
            [],
            StudentLimits(),
            0,
        )


def test_tokenizer_batch_encoding_and_arguments() -> None:
    class BatchTokenizer:
        def apply_chat_template(
            self, conversation: list[dict[str, Any]], **kwargs: Any
        ) -> dict[str, Any]:
            assert conversation[0]["tool_calls"][0]["function"]["arguments"] == {
                "filepath": "source.py"
            }
            return {"input_ids": list(range(120)), "attention_mask": [1] * 120}

    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"arguments": '{"filepath":"source.py"}'}}],
        }
    ]
    assert tokens(BatchTokenizer(), messages, []) == 120
    assert isinstance(messages[0]["tool_calls"][0]["function"]["arguments"], str)


def test_cohort_excludes_related_owners_and_is_deterministic() -> None:
    rows = [
        {
            "instance_id": str(i),
            "repo": f"owner{i // 2}/repo{i}",
            "problem_statement": "issue",
            "base_commit": "base",
        }
        for i in range(10)
    ]
    families = {row["instance_id"]: row["repo"].split("/")[0] for row in rows}
    selected, rejected = select_tasks(rows, families, {"owner0"}, 4, "fixed")
    repeated, _ = select_tasks(list(reversed(rows)), families, {"owner0"}, 4, "fixed")
    assert selected == repeated
    assert len({families[row["instance_id"]] for row in selected}) == 4
    assert {row["instance_id"] for row in rejected} == {"0", "1"}


def test_cohort_rejects_verifier_fields() -> None:
    with pytest.raises(ValueError, match="undeclared"):
        select_tasks(
            [{"instance_id": "a", "repo": "owner/repo", "test_patch": "secret"}],
            {"a": "owner"},
            set(),
            1,
            "seed",
        )


def test_compressor_receives_only_rollout_and_execution_error() -> None:
    request = compression_request(
        "issue", {"messages": []}, [], StudentLimits(), 0, "edit did not match"
    )
    payload = json.loads(request[1]["content"])
    assert payload["previous_replay_or_budget_error"] == "edit did not match"
    assert not {"test_patch", "FAIL_TO_PASS", "verification"} & payload.keys()


def test_compressor_omits_duplicate_history_and_keeps_final_patch() -> None:
    rollout = {
        "messages": [{"content": "duplicate history"}],
        "executed_tools": [{"result": "actual result"}],
        "reasoning_by_call": [{"reasoning": "actual reasoning"}],
        "final_production_patch": "verified patch",
    }
    payload = json.loads(
        compression_request("issue", rollout, [], StudentLimits(), 0, "")[1]["content"]
    )
    assert payload["successful_rollout"]["executed_tools"] == rollout["executed_tools"]
    assert payload["successful_rollout"]["final_production_patch"] == "verified patch"
    assert "duplicate history" not in json.dumps(payload)


def test_oversized_compression_keeps_whole_real_observations() -> None:
    ledger = [
        {"tool": "read_file", "arguments": {"filepath": "unrelated.py"}, "result": "X" * 5000},
        {
            "tool": "read_file",
            "arguments": {"filepath": "pkg/core.py"},
            "result": "exact base source",
        },
    ]
    rollout = {
        "executed_tools": ledger,
        "reasoning_by_call": [{"reasoning": "R" * 5000}],
        "final_production_patch": "diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-old\n+new\n",
    }
    request = compression_request("issue", rollout, [], StudentLimits(), 0, "")
    fitted = fit_request(request, lambda rows: len(json.dumps(rows)), 4500)
    selected = json.loads(fitted[1]["content"])["successful_rollout"]
    assert len(json.dumps(fitted)) <= 4500
    assert selected["executed_tools"] == [ledger[1]]
    assert selected["selected_source_indices"] == [1]
    assert json.loads(request[1]["content"])["successful_rollout"]["executed_tools"] == ledger


def test_unfinished_compressor_request_stays_unknown(tmp_path: Path) -> None:
    directory = tmp_path / "artifacts/task/teacher-0/compressed-0"
    directory.mkdir(parents=True)
    with gzip.open(directory / "requests.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"request": {"messages": []}}) + "\n")
    report = usage_cost(tmp_path)
    assert not report["complete_cost"]
    assert report["unfinished_requests"][0]["responses"] == 0


def test_capture_pending_request_blocks_complete_cost(tmp_path: Path) -> None:
    capture = ProviderCapture(tmp_path)
    capture.calls = [
        {
            "index": 0,
            "wall_s": 1,
            "response": {"usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        }
    ]
    capture.started[1] = (0, {})
    assert not capture.summary()["usage_complete"]
    assert capture.summary()["unfinished_requests"] == 1


@pytest.fixture
def frozen_cohort(tmp_path: Path) -> tuple[Path, CollectionConfig, Path]:
    parent = tmp_path / "parent"
    policy = parent / "policy"
    policy.mkdir(parents=True)
    (policy / "prompt.md").write_text("original policy")
    snapshot = parent / "solver/snapshots/task.tgz"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"pinned base")
    evidence = parent / "evaluator/evidence/task"
    evidence.mkdir(parents=True)
    archive = parent / "evaluator/image-archives/env.tar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"pinned environment")
    write_json(evidence / "verification.json", {"status": "accepted"})
    write_json(evidence / "image-archive.json", {"path": str(archive), "sha256": digest(archive)})
    (parent / "tasks.jsonl").write_text(
        json.dumps({"instance_id": "task", "repo": "owner/repo"}) + "\n"
    )
    (parent / "evaluator/tasks.jsonl").write_text(
        json.dumps({"instance_id": "task", "test_patch": "withheld"}) + "\n"
    )
    config = CollectionConfig(
        tasks=1, docker_host="unix:///dedicated.sock", gemma_tokenizer="local"
    )
    write_json(parent / "config.json", config.model_dump())
    write_json(
        parent / "manifest.json",
        {
            "config_sha256": digest(parent / "config.json"),
            "tasks_sha256": digest(parent / "tasks.jsonl"),
            "evaluator_tasks_sha256": digest(parent / "evaluator/tasks.jsonl"),
            "policy_hashes": {"prompt.md": digest(policy / "prompt.md")},
            "bindings": {
                "task": {
                    "snapshot": str(snapshot),
                    "snapshot_sha256": digest(snapshot),
                    "evidence": str(evidence),
                    "evidence_hashes": {f.name: digest(f) for f in evidence.iterdir()},
                    "license": "MIT",
                }
            },
            "n_families": 1,
        },
    )
    return parent, config, policy


def test_cohort_revision_retains_ids_and_pins_environment(
    frozen_cohort: tuple[Path, CollectionConfig, Path], tmp_path: Path
) -> None:
    parent, config, policy = frozen_cohort
    original = (parent / "manifest.json").read_bytes()
    child = tmp_path / "child"
    revised = revise_cohort(
        parent, child, config.model_copy(update={"teacher_output_tokens": 8192}), policy
    )
    assert (parent / "manifest.json").read_bytes() == original
    assert (parent / "tasks.jsonl").read_bytes() == (child / "tasks.jsonl").read_bytes()
    evidence = Path(revised["bindings"]["task"]["evidence"])
    archive = json.loads((evidence / "image-archive.json").read_text())
    assert Path(archive["path"]).is_relative_to(child)
    assert digest(Path(archive["path"])) == archive["sha256"]


def test_revision_cannot_reselect_tasks(
    frozen_cohort: tuple[Path, CollectionConfig, Path], tmp_path: Path
) -> None:
    parent, config, policy = frozen_cohort
    with pytest.raises(ValueError, match="retain"):
        revise_cohort(
            parent, tmp_path / "child", config.model_copy(update={"seed": "new seed"}), policy
        )


def test_revision_pins_shared_archive_without_restoring_all_images(
    frozen_cohort: tuple[Path, CollectionConfig, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gemma4_agent.data_pipeline.image_archive_store import shared_pointer

    parent, config, policy = frozen_cohort
    archive = parent / "evaluator/image-archives/env.tar.gz"
    expected = digest(archive)
    pointer = shared_pointer(archive)
    pointer.write_text(json.dumps({"sha256": expected, "diagnostic": True}))
    archive.unlink()
    checked: list[tuple[Path, str]] = []

    def validate(path: Path, sha256: str) -> None:
        assert json.loads(shared_pointer(path).read_text())["sha256"] == sha256
        checked.append((path, sha256))

    def forbidden_restore(*_: object) -> None:
        pytest.fail("Cohort freezing must not materialize every full native image")

    monkeypatch.setattr("gemma4_agent.trajectories.cohort.shared_record", validate)
    monkeypatch.setattr("gemma4_agent.trajectories.cohort.pin_image_archive", forbidden_restore)
    child = tmp_path / "shared-child"
    revised = revise_cohort(parent, child, config, policy)
    target = child / "evaluator/image-archives/env.tar.gz"
    assert checked == [(archive, expected)]
    assert not archive.exists()
    assert not target.exists()
    assert shared_pointer(target).read_bytes() == pointer.read_bytes()
    evidence = Path(revised["bindings"]["task"]["evidence"])
    assert json.loads((evidence / "image-archive.json").read_text()) == {
        "path": str(target),
        "sha256": expected,
    }


def test_report_keeps_pending_denominator_and_requires_audit(
    frozen_cohort: tuple[Path, CollectionConfig, Path],
) -> None:
    parent, _, _ = frozen_cohort
    report = collection_report(parent)
    assert report["planned"] == 1
    assert report["pending"] == 1
    assert report["teacher_any_attempt_yield_all_planned"] == 0
    assert report["accepted_by_audit"] is None
    assert report["per_item"][0]["outcome"] == "pending"
    with pytest.raises(ValueError, match="all planned"):
        collection_report(parent, require_complete=True)


@pytest.fixture
def original() -> dict[str, Any]:
    return {
        "required_f2p": ["new"],
        "required_p2p": ["old"],
        "stages": [
            {"stage": "base", "tests": {"old": "pass", "optional": "skip"}},
            {"stage": "gold", "tests": {"old": "pass", "new": "pass", "optional": "skip"}},
        ],
    }


@pytest.mark.parametrize(
    ("tests", "exit_code", "passed"),
    [
        ({"old": "pass", "new": "pass", "optional": "skip"}, 0, True),
        ({"old": "pass", "new": "skip", "optional": "skip"}, 0, False),
        ({"old": "pass", "new": "pass"}, 0, False),
        ({"old": "pass", "new": "pass", "optional": "skip"}, 1, False),
        ({"old": "error", "new": "pass", "optional": "skip"}, 0, False),
    ],
)
def test_independent_acceptance(
    tests: dict[str, str], exit_code: int, passed: bool, original: dict[str, Any]
) -> None:
    assert accepted_tests(tests, exit_code, original)[0] is passed


@pytest.mark.parametrize(
    "path", ["tests/check.py", "pkg/test_x.py", "pyproject.toml", "../outside.py"]
)
def test_patch_cannot_change_verification_or_setup(path: str) -> None:
    patch = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"
    with pytest.raises(ValueError, match="protected"):
        production_patch(patch, set())


def test_patch_allows_production_source() -> None:
    production_patch(
        "diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-old\n+new\n",
        set(),
    )


def test_interrupted_provider_usage_stays_unknown(tmp_path: Path) -> None:
    stage = tmp_path / "artifacts/task/teacher-0"
    stage.mkdir(parents=True)
    (stage / "solve.json").write_text(json.dumps({"error": "TimeoutError"}))
    with gzip.open(stage / "provider.jsonl.gz", "wt") as stream:
        stream.write(
            json.dumps(
                {
                    "wall_s": 2,
                    "response": {"usage": {"prompt_tokens": 100, "completion_tokens": 20}},
                }
            )
            + "\n"
        )
    report = usage_cost(tmp_path)
    assert report["completion_tokens_known"] == 20
    assert not report["complete_cost"]
    assert report["interrupted_calls_possible"][0]["additional_usage"] is None
