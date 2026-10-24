import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gemma4_agent.trajectories import guided_diagnostics as subject
from gemma4_agent.trajectories.contracts import CollectionConfig, digest
from gemma4_agent.trajectories.natural import NaturalSettings


@pytest.fixture
def raw_diagnostic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    root = tmp_path / "parent"
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    root.mkdir()
    (root / "evaluator").mkdir()
    snapshot = root / "base.tgz"
    snapshot.write_bytes(b"declared snapshot bytes; never executed")
    (evidence / "config.json").write_text(json.dumps({"repositories": [{}]}))
    task = {
        "instance_id": "fixture-1",
        "repo": "fixture/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Return one.",
    }
    patch = "--- a/value.py\n+++ b/value.py\n@@ -1 +1 @@\n-value = 0\n+value = 1\n"
    (root / "evaluator/tasks.jsonl").write_text(
        json.dumps(
            {
                "instance_id": task["instance_id"],
                "patch": patch,
                "test_patch": "PRIVATE_TEST_MARKER",
            }
        )
        + "\n"
    )
    manifest = {
        "bindings": {
            task["instance_id"]: {
                "evidence": str(evidence),
                "snapshot": str(snapshot),
                "snapshot_sha256": digest(snapshot),
            }
        }
    }
    config = CollectionConfig.model_construct(
        gemma_tokenizer="fixture-tokenizer", docker_host="unix:///unused"
    )
    monkeypatch.setattr(subject, "validate_inputs", lambda _: (config, manifest))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: object())),
    )
    policies = tmp_path / "policies"
    policies.mkdir()
    (policies / "natural_rollout.md").write_text("fixture policy")
    arm = tmp_path / "arm"
    arm.mkdir()
    (arm / "registration.json").write_text("{}")
    output = arm / "artifacts" / task["instance_id"]
    state = SimpleNamespace(
        errors=[None],
        native=[True],
        calls=[],
        verify_calls=[],
        stops=[],
        lineage=[],
        usage_complete=True,
        encode_error=False,
    )

    class Sandbox:
        def __init__(self, *_: Any) -> None:
            self.containers: set[str] = set()

        def image(self, *_: Any) -> str:
            return "declared-image"

        def start(self, *args: Any) -> str:
            name = str(args[-1])
            self.containers.add(name)
            return name

        def prepare(self, *_: Any) -> None:
            pass

        def stop(self, name: str) -> None:
            state.stops.append(name)
            self.containers.discard(name)

    monkeypatch.setattr(subject, "NativeSandbox", Sandbox)

    async def rollout(*args: Any, **kwargs: Any) -> dict[str, Any]:
        directory = args[6]
        directory.mkdir(parents=True)
        hint = kwargs["teaching_hint"]
        state.calls.append({"task": args[4].copy(), "hint": hint.model_dump() if hint else None})
        error = state.errors[min(len(state.calls) - 1, len(state.errors) - 1)]
        (directory / "messages.json").write_text("[]")
        (directory / "declared-tools.json").write_text("[]")
        (directory / "workspace.diff").write_text(patch)
        (directory / "patch.diff").write_text(patch if error is None else "")
        return {
            "error": error,
            "provider": {"usage_complete": state.usage_complete},
            "tool_wall_s": 1.0,
        }

    def provider_check(*args: Any) -> None:
        if not args[1]["usage_complete"]:
            raise ValueError("Incomplete usage")

    def lineage(*args: Any, **kwargs: Any) -> None:
        hint = kwargs["teaching_hint"]
        state.lineage.append(hint.model_dump() if hint else None)

    def encode(*_: Any) -> dict[str, Any]:
        if state.encode_error:
            raise ValueError("Mask audit failed")
        return {"budget": {"passed": True, "generated_tokens": 100}}

    def verify(*args: Any) -> dict[str, Any]:
        state.verify_calls.append({"evaluator": args[4], "patch_name": args[6].name})
        assert args[4]["test_patch"] == "PRIVATE_TEST_MARKER"
        return {"passed": state.native[min(len(state.verify_calls) - 1, len(state.native) - 1)]}

    monkeypatch.setattr(subject, "public_rollout", rollout)
    monkeypatch.setattr(subject, "check_provider_lineage", provider_check)
    monkeypatch.setattr(subject, "check_generation_lineage", lineage)
    monkeypatch.setattr(subject, "encode_natural", encode)
    monkeypatch.setattr(subject, "verify", verify)
    return SimpleNamespace(root=root, task=task, output=output, policies=policies, state=state)


def run_fixture(fixture: SimpleNamespace, **updates: Any) -> dict[str, Any]:
    settings = NaturalSettings(
        public_attempts=2, attempt_seconds=1800, teaching_mode="reference_solution", **updates
    )
    return asyncio.run(
        subject.diagnose_guided_native_task(
            fixture.root, fixture.task, settings, fixture.output, fixture.policies
        )
    )


def test_native_success_is_always_quarantined_without_sft_or_critic_exports(
    raw_diagnostic: SimpleNamespace,
) -> None:
    result = run_fixture(raw_diagnostic)
    assert result["complete_budget_native"]
    assert result["first_complete_budget_native_attempt"] == 0
    assert len(result["attempts"]) == 1
    assert result["accepted"] is result["training_qualified"] is False
    assert result["private_expert_calls"] == result["critic_calls"] == 0
    assert not result["replay_performed"]
    assert not list(raw_diagnostic.output.rglob("sft*"))
    assert "PRIVATE_TEST_MARKER" not in json.dumps(raw_diagnostic.state.calls)
    assert len(raw_diagnostic.state.lineage) == len(raw_diagnostic.state.stops) == 1


def test_blind_deepseek_dispatch_never_builds_or_supplies_private_teaching(
    raw_diagnostic: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f = raw_diagnostic
    config, manifest = subject.validate_inputs(f.root)
    config = config.model_copy(
        update={"teacher_protocol": "deepseek_relay", "model": "deepseek-flash"}
    )
    monkeypatch.setattr(subject, "validate_inputs", lambda _: (config, manifest))
    result = asyncio.run(
        subject.diagnose_guided_native_task(
            f.root,
            f.task,
            NaturalSettings(public_attempts=2, attempt_seconds=1800, teaching_mode="unassisted"),
            f.output,
            f.policies,
            source_method="blind_native_v1",
            source_completion_limit=8192,
        )
    )
    assert result["complete_budget_native"]
    assert result["actor_teaching_mode"] == "unassisted"
    assert f.state.calls[0]["hint"] is None
    assert f.state.lineage == [None]
    assert "PRIVATE_TEST_MARKER" not in json.dumps(f.state.calls)
    assert not (f.output / "teaching-hint.json").exists()
    assert not result["training_qualified"]


def test_partial_patch_native_pass_does_not_become_completed_trace_success(
    raw_diagnostic: SimpleNamespace,
) -> None:
    raw_diagnostic.state.errors = ["Online student budget exceeded"]
    result = run_fixture(raw_diagnostic)
    assert not result["complete_budget_native"]
    assert result["native_on_partial_or_invalid_trace"]
    assert len(result["attempts"]) == 2
    assert all(row["partial_or_invalid_trace"] for row in result["attempts"])
    assert all(row["patch_name"] == "workspace.diff" for row in raw_diagnostic.state.verify_calls)


def test_second_attempt_uses_original_task_and_hint_without_native_feedback(
    raw_diagnostic: SimpleNamespace,
) -> None:
    raw_diagnostic.state.native = [False, True]
    result = run_fixture(raw_diagnostic)
    assert result["first_complete_budget_native_attempt"] == 1
    assert raw_diagnostic.state.calls[0] == raw_diagnostic.state.calls[1]
    assert result["accepted"] is False


def test_unknown_usage_blocks_structural_success_and_native_check(
    raw_diagnostic: SimpleNamespace,
) -> None:
    raw_diagnostic.state.usage_complete = False
    result = run_fixture(raw_diagnostic)
    assert not result["complete_budget_native"]
    assert not raw_diagnostic.state.verify_calls
    assert all("Incomplete usage" in row["error"] for row in result["attempts"])


@pytest.mark.parametrize("solver_error", [None, "Synthetic truncated original response"])
def test_cleanup_failure_cannot_hide_original_solver_error_or_usage(
    raw_diagnostic: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    solver_error: str | None,
) -> None:
    raw_diagnostic.state.errors = [solver_error]

    def stop_failure(self: Any, container: str) -> None:
        raise RuntimeError("Synthetic owned-container removal still in progress")

    monkeypatch.setattr(subject.NativeSandbox, "stop", stop_failure)
    result = run_fixture(raw_diagnostic)
    assert not result["complete_budget_native"]
    assert not raw_diagnostic.state.verify_calls
    for row in result["attempts"]:
        assert row["solver_error"] == solver_error
        assert row["usage_complete"] is True
        assert "removal still in progress" in row["source_cleanup_error"]
        assert row["native_checked"] is False


def test_both_unexpected_source_failure_and_cleanup_failure_remain_visible(
    raw_diagnostic: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def rollout_failure(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("Synthetic source-stage failure")

    def stop_failure(self: Any, container: str) -> None:
        raise RuntimeError("Synthetic cleanup failure")

    monkeypatch.setattr(subject, "public_rollout", rollout_failure)
    monkeypatch.setattr(subject.NativeSandbox, "stop", stop_failure)
    result = run_fixture(raw_diagnostic)
    assert not result["complete_budget_native"]
    assert not raw_diagnostic.state.verify_calls
    assert all("source-stage failure" in row["source_stage_error"] for row in result["attempts"])
    assert all("cleanup failure" in row["source_cleanup_error"] for row in result["attempts"])


def test_mask_failure_is_retained_without_export_or_native_success(
    raw_diagnostic: SimpleNamespace,
) -> None:
    raw_diagnostic.state.encode_error = True
    result = run_fixture(raw_diagnostic)
    assert not result["complete_budget_native"]
    assert all("Mask audit failed" in row["error"] for row in result["attempts"])
    assert len(raw_diagnostic.state.stops) == 2


def test_changed_snapshot_stays_in_denominator_without_model_call(
    raw_diagnostic: SimpleNamespace,
) -> None:
    (raw_diagnostic.root / "base.tgz").write_bytes(b"changed")
    result = run_fixture(raw_diagnostic)
    assert not result["complete_budget_native"]
    assert "snapshot changed" in result["error"]
    assert not raw_diagnostic.state.calls
    assert (raw_diagnostic.output / "result.json").exists()


@pytest.mark.parametrize(
    "updates",
    [
        {"teaching_mode": "unassisted"},
        {"independent_assertion_review": True},
        {"independent_evidence_brief": True},
        {"public_attempts": 3},
        {"attempt_seconds": 1801},
        {"response_tokens": 4097},
    ],
)
def test_raw_study_refuses_undeclared_unassisted_or_critic_recipe(updates: dict[str, Any]) -> None:
    settings = NaturalSettings.model_validate(
        {
            "public_attempts": 2,
            "attempt_seconds": 1800,
            "factual_review_granularity": "message",
            "teaching_mode": "reference_solution",
            **updates,
        }
    )
    with pytest.raises(ValueError, match="Raw guided diagnostics"):
        subject.require_guided_diagnostic_settings(settings)


@pytest.mark.parametrize("new_profile", [False, True])
def test_new_preparation_profile_stays_private_and_does_not_qualify_raw_output(
    raw_diagnostic: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    new_profile: bool,
) -> None:
    original = subject.NativeSandbox
    selected = {}

    def sandbox(host: str, owner: str, **kwargs: Any) -> Any:
        selected.update(kwargs)
        return original(host, owner)

    monkeypatch.setattr(subject, "NativeSandbox", sandbox)
    result = asyncio.run(
        subject.diagnose_guided_native_task(
            raw_diagnostic.root,
            raw_diagnostic.task,
            NaturalSettings(
                teaching_mode="reference_solution", public_attempts=2, attempt_seconds=1800
            ),
            raw_diagnostic.output,
            raw_diagnostic.policies,
            native_preparation="bounded_native_v2" if new_profile else "bounded_native_v1",
            native_extraction="preserve_safe_original_symlinks_v1" if new_profile else "data_v1",
        )
    )
    assert selected == {
        "preparation": "bounded_native_v2" if new_profile else "bounded_native_v1",
        "preparation_directory": raw_diagnostic.output / "native-preparations",
        **({"extraction_profile": "preserve_safe_original_symlinks_v1"} if new_profile else {}),
    }
    assert result["native_preparation_profile"] == (
        "bounded_native_v2" if new_profile else "bounded_native_v1"
    )
    assert result["native_extraction_profile"] == (
        "preserve_safe_original_symlinks_v1" if new_profile else "data_v1"
    )
    assert result["complete_budget_native"]
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    assert str(selected["preparation_directory"]) not in json.dumps(raw_diagnostic.state.calls)


@pytest.mark.parametrize(
    "method",
    [
        "online_handoff_v1",
        "online_handoff_v2",
        "prospective_action_guidance_v1",
        "bound_action_guidance_v1",
        "json_action_guidance_v1",
    ],
)
def test_raw_guided_dispatch_uses_its_source_auditor_and_never_legacy_lineage(
    raw_diagnostic: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, method: Any
) -> None:
    from gemma4_agent.trajectories import action_guidance_rollout as prospective
    from gemma4_agent.trajectories import teaching_handoff_rollout as handoff

    f = raw_diagnostic
    config, manifest = subject.validate_inputs(f.root)
    config.teacher_tokenizer = "fixture-teacher-tokenizer"
    is_bound = method == "bound_action_guidance_v1"
    is_json = method == "json_action_guidance_v1"
    is_prospective = method in {
        "prospective_action_guidance_v1",
        "bound_action_guidance_v1",
        "json_action_guidance_v1",
    }
    name = (
        "json_action_guide.md"
        if is_json
        else "bound_action_guide.md"
        if is_bound
        else "action_guide.md"
        if is_prospective
        else "construction_builder.md"
        if method == "online_handoff_v2"
        else "handoff_builder.md"
    )
    if is_prospective:
        (
            f.policies
            / (
                "json_action_actor.md"
                if is_json
                else "bound_action_actor.md"
                if is_bound
                else "action_guided_actor.md"
            )
        ).write_text("private action-only proposal instruction")
    (f.policies / name).write_text("private explicit handoff policy")
    f.state.handoff = []
    f.state.audits = []

    async def rollout(*args: Any, **kwargs: Any) -> dict[str, Any]:
        directory = args[8] if is_prospective else args[7]
        directory.mkdir(parents=True)
        f.state.handoff.append(
            {
                "task": args[4],
                "builder_policy": args[6],
                "hint": kwargs["teaching_hint"].model_dump(),
                "method": kwargs.get("method", method),
                "action_binding": kwargs.get("action_binding"),
            }
        )
        (directory / "messages.json").write_text("[]")
        (directory / "declared-tools.json").write_text("[]")
        (directory / "patch.diff").write_text(
            "--- a/value.py\n+++ b/value.py\n@@ -1 +1 @@\n-value = 0\n+value = 1\n"
        )
        return {"error": None, "provider": {"usage_complete": True}, "tool_wall_s": 1.0}

    def audit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        f.state.audits.append(
            {
                "task": args[2],
                "method": kwargs.get("method", method),
                "action_binding": kwargs.get("action_binding"),
            }
        )
        return {"training_qualified": False, "phase_provenance": "mock"}

    monkeypatch.setattr(subject, "validate_inputs", lambda _: (config, manifest))
    if is_prospective:
        monkeypatch.setattr(prospective, "action_guidance_rollout", rollout)
        monkeypatch.setattr(prospective, "audit_guided_action_generation", audit)
    else:
        monkeypatch.setattr(handoff, "handoff_rollout", rollout)
        monkeypatch.setattr(handoff, "audit_handoff_generation", audit)
    settings = NaturalSettings(
        public_attempts=1, attempt_seconds=1800, teaching_mode="reference_solution"
    )
    result = asyncio.run(
        subject.diagnose_guided_native_task(
            f.root,
            f.task,
            settings,
            f.output,
            f.policies,
            source_method=method,
            source_completion_limit=8192,
        )
    )
    assert result["complete_budget_native"]
    assert result["source_method"] == method
    assert result["source_completion_limit"] == 8192
    assert f.state.lineage == []
    assert f.state.calls == []
    assert len(f.state.handoff) == len(f.state.audits) == 1
    assert f.state.handoff[0]["method"] == f.state.audits[0]["method"] == method
    if is_prospective:
        assert (
            f.state.handoff[0]["action_binding"]
            == f.state.audits[0]["action_binding"]
            == (
                "json_proposal_or_read_v1"
                if is_json
                else "current_proposal_v1"
                if is_bound
                else "advisory"
            )
        )
    assert "PRIVATE_TEST_MARKER" not in json.dumps(f.state.handoff)
    assert not result["training_qualified"]


@pytest.mark.parametrize("native", [[True], [False, True]])
def test_public_curation_dispatch_uses_unassisted_actor_and_its_own_source_auditor(
    raw_diagnostic: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, native: list[bool]
) -> None:
    from gemma4_agent.trajectories import public_curation_rollout as curated

    f = raw_diagnostic
    config, manifest = subject.validate_inputs(f.root)
    config = config.model_copy(update={"teacher_tokenizer": "new-mocked-teacher-tokenizer"})
    monkeypatch.setattr(subject, "validate_inputs", lambda _: (config, manifest))
    (f.policies / "public_candidate_selector.md").write_text("NEW_PRIVATE_SELECTOR_POLICY")
    f.state.native = native
    routes = []
    audits = []

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        routes.append({"settings": args[1].model_dump(), "selector": args[6]})
        return await subject.public_rollout(*args[:6], *args[7:9], **kwargs)

    def audit(*args: Any) -> dict[str, Any]:
        audits.append({"settings": args[1].model_dump(), "selector": args[4], "directory": args[6]})
        return {"complete": True, "accepted": False, "training_qualified": False}

    monkeypatch.setattr(curated, "public_curation_rollout", generate)
    monkeypatch.setattr(curated, "audit_public_curation_generation", audit)
    settings = NaturalSettings(
        public_attempts=2,
        attempt_seconds=1800,
        teaching_mode="reference_solution",
        response_tokens=4096,
    )
    result = asyncio.run(
        subject.diagnose_guided_native_task(
            f.root,
            f.task,
            settings,
            f.output,
            f.policies,
            source_method="public_candidate_curation_v1",
            source_completion_limit=8192,
        )
    )
    assert result["complete_budget_native"]
    assert result["first_complete_budget_native_attempt"] == len(native) - 1
    assert result["actor_teaching_mode"] == "unassisted"
    assert (
        result["source_completion_scope"]
        == "selected_actor8192_all_actor_factory16384_selector16384"
    )
    assert all(row["settings"]["teaching_mode"] == "unassisted" for row in routes)
    assert all(row["settings"]["response_tokens"] == 4096 for row in routes)
    assert routes[0]["selector"] == "NEW_PRIVATE_SELECTOR_POLICY"
    assert len(routes) == len(audits) == len(native)
    assert not f.state.lineage
    assert not result["accepted"]
    assert settings.teaching_mode == "reference_solution"
    assert all((row["directory"] / "public-curation-audit.json").exists() for row in audits)
    assert "PRIVATE_TEST_MARKER" not in json.dumps(f.state.calls)


@pytest.mark.parametrize("native", [[True], [False, True]])
def test_process_graph_dispatch_uses_new_runtime_and_ancestry_auditor(
    raw_diagnostic: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, native: list[bool]
) -> None:
    from gemma4_agent.trajectories import process_graph_audit, process_graph_rollout

    f = raw_diagnostic
    config, manifest = subject.validate_inputs(f.root)
    config = config.model_copy(update={"teacher_tokenizer": "new-mocked-teacher-tokenizer"})
    monkeypatch.setattr(subject, "validate_inputs", lambda _: (config, manifest))
    for name in ("plan", "critique", "assess"):
        (f.policies / f"process_graph_{name}.md").write_text("New private graph " + name)
    f.state.native = native
    routes = []
    audits = []

    async def generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        routes.append({"settings": args[1].model_dump(), "policies": args[6], "task": args[4]})
        return await subject.public_rollout(
            *args[:6], *args[7:9], teaching_hint=kwargs["teaching_hint"]
        )

    def audit(*args: Any) -> dict[str, Any]:
        audits.append({"settings": args[1].model_dump(), "policies": args[4], "directory": args[6]})
        return {"complete": True, "accepted": False, "training_qualified": False}

    monkeypatch.setattr(process_graph_rollout, "process_graph_rollout", generate)
    monkeypatch.setattr(process_graph_audit, "audit_process_graph_generation", audit)
    result = asyncio.run(
        subject.diagnose_guided_native_task(
            f.root,
            f.task,
            NaturalSettings(
                public_attempts=2, attempt_seconds=1800, teaching_mode="reference_solution"
            ),
            f.output,
            f.policies,
            source_method="process_graph_realization_v3",
            source_completion_limit=8192,
        )
    )
    assert result["complete_budget_native"]
    assert result["first_complete_budget_native_attempt"] == len(native) - 1
    assert result["actor_teaching_mode"] == "unassisted"
    assert (
        result["source_completion_scope"]
        == "selected_actor8192_all_actor_factory24576_private_factory32768"
    )
    assert len(routes) == len(audits) == len(native)
    assert set(routes[0]["policies"]) == {"graph", "critique", "assessment"}
    assert all(row["settings"]["teaching_mode"] == "unassisted" for row in routes)
    assert all((row["directory"] / "process-graph-audit.json").exists() for row in audits)
    assert not f.state.lineage
    assert not result["accepted"]
    assert "PRIVATE_TEST_MARKER" not in json.dumps(routes)
