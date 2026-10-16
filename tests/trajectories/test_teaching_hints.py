import gzip
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig, digest
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_generation_lineage,
    public_generation_request,
    public_prefix,
    review_request,
)
from gemma4_agent.trajectories.natural_factory import audit_natural_record
from gemma4_agent.trajectories.teaching_hints import (
    TeachingMode,
    build_teaching_hint,
    hint_training_method,
    localization_hint,
    require_hint_task,
    teacher_generation_messages,
)


@pytest.fixture
def task() -> dict[str, Any]:
    return {
        "instance_id": "new-hinted-task",
        "repo": "owner/repo",
        "base_commit": "b" * 40,
        "problem_statement": "Correct the documented return value.",
        "test_patch": "WITHHELD_TEST_BYTES",
        "hints_text": "UNREGISTERED_OLD_HINT",
    }


@pytest.fixture
def patch() -> str:
    return "diff --git a/src/api.py b/src/api.py\n--- a/src/api.py\n+++ b/src/api.py\n@@ -1 +1 @@\n-return 123456\n+return 987654\n"


def test_hint_retains_only_localization_and_declared_source_hashes(task: dict, patch: str) -> None:
    hint = localization_hint(task, patch)
    assert hint.paths == ["src/api.py"]
    assert hint.issue_sha256 == hashlib.sha256(task["problem_statement"].encode()).hexdigest()
    assert hint.reference_patch_sha256 == hashlib.sha256(patch.encode()).hexdigest()
    teacher = teacher_generation_messages(public_prefix(task, "policy"), hint)
    raw = json.dumps(teacher)
    assert "src/api.py" in raw
    assert all(
        text not in raw
        for text in ["123456", "987654", "@@", "WITHHELD_TEST_BYTES", "UNREGISTERED_OLD_HINT"]
    )
    assert "offline" in raw.lower()
    assert "private" in raw.lower()


@pytest.mark.parametrize(
    "path",
    [
        "../api.py",
        "/tmp/api.py",
        "src/../api.py",
        "tests/test_api.py",
        ".git/config",
        "pyproject.toml",
        "src/a;echo.py",
    ],
)
def test_hint_refuses_unsafe_or_nonproduction_paths(task: dict, patch: str, path: str) -> None:
    with pytest.raises(ValueError, match=r"protected|production path"):
        localization_hint(task, patch.replace("src/api.py", path))


@pytest.mark.parametrize("field", ["instance_id", "repo", "base_commit", "problem_statement"])
def test_hint_is_bound_to_original_task_and_issue(task: dict, patch: str, field: str) -> None:
    hint = localization_hint(task, patch)
    changed = {**task, field: task[field] + " changed"}
    with pytest.raises(ValueError, match="different task or issue"):
        require_hint_task(hint, changed)


def test_teacher_only_context_does_not_mutate_student_or_critic_prefix(
    task: dict, patch: str
) -> None:
    hint = localization_hint(task, patch)
    messages = public_prefix(task, "policy")
    messages.append({"role": "assistant", "content": "I will read the relevant implementation."})
    original = deepcopy(messages)
    teacher = teacher_generation_messages(messages, hint)
    assert messages == original
    assert teacher[1:] == messages[1:]
    assert teacher[0] != messages[0]
    review = review_request(task["problem_statement"], messages, "review policy", prefix_index=2)
    assert "src/api.py" not in json.dumps(review)
    assert "OFFLINE LOCALIZATION" not in json.dumps(messages)


def test_guided_request_needs_explicit_mode_and_hint(task: dict, patch: str) -> None:
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    prefix = public_prefix(task, "policy")
    hint = localization_hint(task, patch)
    settings = NaturalSettings(teaching_mode="reference_localization")
    request = public_generation_request(
        config, settings, prefix, [], final=True, teaching_hint=hint
    )
    assert request["messages"] == teacher_generation_messages(prefix, hint)
    with pytest.raises(ValueError, match="disagree"):
        public_generation_request(config, settings, prefix, [], final=True)
    with pytest.raises(ValueError, match="disagree"):
        public_generation_request(
            config, NaturalSettings(), prefix, [], final=True, teaching_hint=hint
        )
    assert (
        public_generation_request(config, NaturalSettings(), prefix, [], final=True)["messages"]
        == prefix
    )


def test_guided_mode_cannot_silently_enable_per_step_resampling() -> None:
    with pytest.raises(ValueError, match="single-response"):
        NaturalSettings(teaching_mode="reference_localization", response_candidates=2)


def test_full_reference_variant_is_explicit_and_cannot_be_mislabeled_as_weak_hint(
    task: dict, patch: str
) -> None:
    hint = build_teaching_hint(task, patch, "reference_solution")
    assert hint is not None
    prefix = public_prefix(task, "policy")
    actual = teacher_generation_messages(prefix, hint)
    assert patch in actual[0]["content"]
    assert "WITHHELD_TEST_BYTES" not in json.dumps(actual)
    assert "UNREGISTERED_OLD_HINT" not in json.dumps(actual)
    assert prefix == public_prefix(task, "policy")
    assert hint_training_method(hint) == "privileged_reference_distillation"
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    with pytest.raises(ValueError, match="disagree"):
        public_generation_request(
            config,
            NaturalSettings(teaching_mode="reference_localization"),
            prefix,
            [],
            final=True,
            teaching_hint=hint,
        )
    assert (
        public_generation_request(
            config,
            NaturalSettings(teaching_mode="reference_solution"),
            prefix,
            [],
            final=True,
            teaching_hint=hint,
        )["messages"]
        == actual
    )


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "missing_hint",
        "changed_hint",
        "future_observation",
        "rewritten_reasoning",
        "wrong_task",
    ],
)
@pytest.mark.parametrize("mode", ["reference_localization", "reference_solution"])
def test_audit_binds_actual_guided_requests_and_unchanged_targets(
    tmp_path: Path, task: dict, patch: str, mutation: str | None, mode: TeachingMode
) -> None:
    hint = build_teaching_hint(task, patch, mode)
    assert hint is not None
    settings = NaturalSettings(teaching_mode=mode)
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    prefix = public_prefix(task, "policy")
    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "I will inspect the implementation before making a behavioral claim.",
        "tool_calls": [
            {
                "id": "hint-call",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"filepath": "src/api.py"}'},
            }
        ],
    }
    request = {"messages": teacher_generation_messages(prefix, hint), "tools": tools}
    response = {"choices": [{"finish_reason": "tool_calls", "message": deepcopy(assistant)}]}
    if mutation == "missing_hint":
        request["messages"] = deepcopy(prefix)
    elif mutation == "changed_hint":
        request["messages"][0]["content"] += " Extra hidden fix"
    elif mutation == "future_observation":
        request["messages"].append({"role": "tool", "content": "Tests passed"})
    elif mutation == "rewritten_reasoning":
        response["choices"][0]["message"]["reasoning_content"] = "A rewritten explanation."
    elif mutation == "wrong_task":
        hint = hint.model_copy(update={"instance_id": "another-task"})
    with gzip.open(tmp_path / "provider.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"request": request, "response": response}) + "\n")
    if mutation is None:
        check_generation_lineage(
            tmp_path, [*prefix, assistant], tools, "policy", task, settings, teaching_hint=hint
        )
    else:
        with pytest.raises(ValueError, match=r"context|bytes|different task"):
            check_generation_lineage(
                tmp_path, [*prefix, assistant], tools, "policy", task, settings, teaching_hint=hint
            )


@pytest.mark.parametrize(
    "mutation",
    [
        "hint_paths",
        "hint_reference_hash",
        "sft_hint_hash",
        "removed_flag",
        "training_method",
        "claim_unassisted",
    ],
)
@pytest.mark.parametrize("mode", ["reference_localization", "reference_solution"])
def test_independent_record_audit_recomputes_hint_and_distillation_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: dict,
    patch: str,
    mutation: str,
    mode: TeachingMode,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "manifest.json").write_text("{}")
    (root / "evaluator").mkdir()
    (root / "evaluator/tasks.jsonl").write_text(
        json.dumps({"instance_id": task["instance_id"], "patch": patch}) + "\n"
    )
    output = tmp_path / "output"
    directory = output / "artifacts" / task["instance_id"] / "public-0"
    directory.mkdir(parents=True)
    (output / "registration.json").write_text(json.dumps({"diagnostic_only": True}))
    bound_hint = build_teaching_hint(task, patch, mode)
    assert bound_hint is not None
    hint = bound_hint.model_dump()
    if mutation == "hint_paths":
        hint["paths"] = ["another.py"]
    elif mutation == "hint_reference_hash":
        hint["reference_patch_sha256"] = "c" * 64
    hint_path = directory.parent / "teaching-hint.json"
    hint_path.write_text(json.dumps(hint))
    sft = {
        "instance_id": task["instance_id"],
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "cohort_sha256": digest(root / "manifest.json"),
        "license_spdx": "MIT",
        "expert_guidance_is_private": True,
        "public_generation_reference_access": True,
        "reasoning_targets": True,
        "diagnostic_only": True,
        "teaching_mode": mode,
        "teacher_guidance_sha256": digest(hint_path),
        "teacher_only_guidance_removed": True,
        "training_method": hint_training_method(bound_hint),
    }
    if mutation == "sft_hint_hash":
        sft["teacher_guidance_sha256"] = "d" * 64
    elif mutation == "removed_flag":
        sft["teacher_only_guidance_removed"] = False
    elif mutation == "training_method":
        sft["training_method"] = "unassisted"
    elif mutation == "claim_unassisted":
        sft["public_generation_reference_access"] = False
    (directory / "sft.json").write_text(json.dumps(sft))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=object))
    monkeypatch.setattr(
        "gemma4_agent.trajectories.natural_factory.validate_inputs",
        lambda _: (
            CollectionConfig(docker_host="unused", gemma_tokenizer="unused"),
            {"bindings": {task["instance_id"]: {"license": "MIT"}}},
        ),
    )
    with pytest.raises(ValueError, match=r"hint differs|provenance changed|isolation metadata"):
        audit_natural_record(
            root,
            task,
            NaturalSettings(teaching_mode=mode),
            directory,
            tmp_path / "policies",
        )
