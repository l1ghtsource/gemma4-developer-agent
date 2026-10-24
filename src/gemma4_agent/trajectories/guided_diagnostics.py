import asyncio
import json
import time
import traceback
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.native_preparation import (
    NativePreparationProfile,
    preparation_profile,
)
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_generation_lineage,
    encode_natural,
    public_rollout,
)
from gemma4_agent.trajectories.pipeline import validate_inputs
from gemma4_agent.trajectories.sandbox import NativeSandbox, SnapshotExtractionProfile
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint, build_teaching_hint
from gemma4_agent.trajectories.verifier import verify


def require_guided_diagnostic_settings(
    settings: NaturalSettings, *, blind_native: bool = False
) -> None:
    """Keep raw generation diagnostics separate from full data admission and resampling."""
    if (
        (settings.teaching_mode == "unassisted") != blind_native
        or settings.response_candidates != 1
        or settings.factual_response_selection
        or settings.independent_assertion_review
        or settings.independent_evidence_brief
        or settings.independent_prefix_scope
        or settings.native_preparation_profile != "legacy"
        or settings.thought_retention != "all"
        or settings.public_attempts > 2
        or settings.attempt_seconds > 1800
        or settings.response_tokens > 4096
    ):
        raise ValueError(
            "Raw guided diagnostics require one guided candidate, no critics, at most two attempts, "
            "1800 seconds per attempt and 4096 response tokens"
        )


async def diagnose_guided_native_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    *,
    native_preparation: NativePreparationProfile = "legacy",
    native_extraction: SnapshotExtractionProfile = "data_v1",
    source_method: Literal[
        "joint",
        "blind_native_v1",
        "budgeted_blind_native_v1",
        "online_handoff_v1",
        "online_handoff_v2",
        "prospective_action_guidance_v1",
        "bound_action_guidance_v1",
        "json_action_guidance_v1",
        "public_candidate_curation_v1",
        "process_graph_realization_v3",
    ] = "joint",
    source_completion_limit: Literal[8192] | None = None,
) -> dict[str, Any]:
    """Measure guided patch generation and budget loss; never export accepted training data."""
    started = time.monotonic()
    from transformers import AutoTokenizer

    blind_native = source_method in {"blind_native_v1", "budgeted_blind_native_v1"}
    require_guided_diagnostic_settings(settings, blind_native=blind_native)
    if (source_method == "budgeted_blind_native_v1") != (
        settings.completion_control == "budgeted_blind_v1"
    ):
        raise ValueError("Diagnostic source method and completion-control profile disagree")
    if source_method not in {
        "joint",
        "blind_native_v1",
        "budgeted_blind_native_v1",
        "online_handoff_v1",
        "online_handoff_v2",
        "prospective_action_guidance_v1",
        "bound_action_guidance_v1",
        "json_action_guidance_v1",
        "public_candidate_curation_v1",
        "process_graph_realization_v3",
    } or (
        source_method not in {"joint", "blind_native_v1", "budgeted_blind_native_v1"}
        and (settings.teaching_mode != "reference_solution" or source_completion_limit != 8192)
    ):
        raise ValueError("Handoff diagnostics require full reference and the shared8192 source cap")
    action_guided = source_method in {
        "prospective_action_guidance_v1",
        "bound_action_guidance_v1",
        "json_action_guidance_v1",
    }
    curated = source_method == "public_candidate_curation_v1"
    graph_guided = source_method == "process_graph_realization_v3"
    actor_settings = (
        settings.model_copy(update={"teaching_mode": "unassisted"})
        if curated or graph_guided
        else settings
    )
    native_preparation = preparation_profile(native_preparation)
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {
        "schema": "quarantined_guided_native_diagnostic_v1",
        "instance_id": task["instance_id"],
        "teaching_mode": settings.teaching_mode,
        "source_method": source_method,
        "source_completion_limit": source_completion_limit,
        "source_completion_scope": (
            "selected_actor8192_all_actor_factory24576_private_factory32768"
            if graph_guided
            else "selected_actor8192_all_actor_factory16384_selector16384"
            if curated
            else "actor_only_separate_private_guide16384"
            if action_guided
            else "all_source_completions"
        ),
        "actor_teaching_mode": actor_settings.teaching_mode,
        "native_preparation_profile": native_preparation,
        "native_extraction_profile": native_extraction,
        "diagnostic_only": True,
        "training_qualified": False,
        "accepted": False,
        "private_expert_calls": 0,
        "critic_calls": 0,
        "replay_performed": False,
        "eligibility_reassessed": False,
        "factual_or_issue_coverage_reviewed": False,
        "attempts": [],
    }
    sandbox = None
    try:
        config, manifest = validate_inputs(root)
        if blind_native and (
            config.teacher_protocol == "glm_vllm" or source_completion_limit != 8192
        ):
            raise ValueError(
                "Blind native pilot requires an explicit DeepSeek profile and8192 source cap"
            )
        binding = manifest["bindings"][task["instance_id"]]
        evidence, snapshot = Path(binding["evidence"]), Path(binding["snapshot"])
        if digest(snapshot) != binding["snapshot_sha256"]:
            raise ValueError("Pinned native base snapshot changed")
        for name, expected in binding.get("evidence_hashes", {}).items():
            if digest(evidence / name) != expected:
                raise ValueError("Pinned native environment changed: " + name)
        evaluator = next(
            json.loads(line)
            for line in (root / "evaluator/tasks.jsonl").read_text().splitlines()
            if json.loads(line)["instance_id"] == task["instance_id"]
        )
        profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
        if settings.teaching_mode == "reference_strategy":
            from gemma4_agent.trajectories.strategy_hints import generate_strategy_hint

            hint = await generate_strategy_hint(
                config,
                task,
                evaluator["patch"],
                output / "strategy-instruction",
                (policies / "strategy_instruction.md").read_text(),
            )
        else:
            hint = build_teaching_hint(task, evaluator["patch"], settings.teaching_mode)
        if hint is None and not blind_native:
            raise ValueError("Raw guided diagnostic has no registered teaching hint")
        if hint is not None:
            write_json(output / "teaching-hint.json", hint.model_dump())
            result["teaching_hint_sha256"] = digest(output / "teaching-hint.json")
        tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
        if tokenizer is None:
            raise ValueError("Pinned Gemma tokenizer is unavailable")
        teacher_tokenizer = None
        builder_policy = None
        actor_policy = None
        graph_policies = None
        if graph_guided:
            graph_policies = {
                stage: (policies / filename).read_text()
                for stage, filename in {
                    "graph": "process_graph_plan.md",
                    "critique": "process_graph_critique.md",
                    "assessment": "process_graph_assess.md",
                }.items()
            }
        if source_method not in {"joint", "blind_native_v1", "budgeted_blind_native_v1"}:
            builder_policy = (
                policies
                / (
                    "process_graph_plan.md"
                    if graph_guided
                    else "public_candidate_selector.md"
                    if curated
                    else "json_action_guide.md"
                    if source_method == "json_action_guidance_v1"
                    else "bound_action_guide.md"
                    if source_method == "bound_action_guidance_v1"
                    else "action_guide.md"
                    if action_guided
                    else "construction_builder.md"
                    if source_method == "online_handoff_v2"
                    else "handoff_builder.md"
                )
            ).read_text()
            if action_guided:
                actor_policy = (
                    policies
                    / (
                        "json_action_actor.md"
                        if source_method == "json_action_guidance_v1"
                        else "bound_action_actor.md"
                        if source_method == "bound_action_guidance_v1"
                        else "action_guided_actor.md"
                    )
                ).read_text()
            if not isinstance(hint, ReferenceSolutionHint) or not config.teacher_tokenizer:
                raise ValueError(
                    "Handoff requires its complete reference and actual teacher tokenizer"
                )
            teacher_tokenizer = AutoTokenizer.from_pretrained(
                config.teacher_tokenizer, local_files_only=True
            )
            if teacher_tokenizer is None:
                raise ValueError("Pinned handoff teacher tokenizer is unavailable")
        owner = digest(output.parent.parent / "registration.json")[:16]
        sandbox = (
            NativeSandbox(
                config.docker_host,
                owner,
                **(
                    {"extraction_profile": native_extraction}
                    if native_extraction != "data_v1"
                    else {}
                ),
            )
            if native_preparation == "legacy"
            else NativeSandbox(
                config.docker_host,
                owner,
                preparation=native_preparation,
                preparation_directory=output / "native-preparations",
                **(
                    {"extraction_profile": native_extraction}
                    if native_extraction != "data_v1"
                    else {}
                ),
            )
        )
        image = await asyncio.to_thread(sandbox.image, evidence)
        policy = (policies / "natural_rollout.md").read_text()
        for attempt in range(settings.public_attempts):
            attempt_started = time.monotonic()
            directory = output / f"attempt-{attempt}"
            row: dict[str, Any] = {
                "attempt": attempt,
                "complete_online_path": False,
                "native_passed": False,
                "native_checked": False,
            }
            result["attempts"].append(row)
            try:
                container = await asyncio.to_thread(
                    sandbox.start, image, snapshot, task["base_commit"], str(directory)
                )
                try:
                    await asyncio.to_thread(
                        sandbox.prepare, container, profile.get("prepare_commands", [])
                    )
                    if graph_guided:
                        from gemma4_agent.trajectories.process_graph_rollout import (
                            process_graph_rollout,
                        )

                        if not isinstance(hint, ReferenceSolutionHint) or graph_policies is None:
                            raise ValueError(
                                "Graph generation lacks its original private reference/policies"
                            )
                        generated = await process_graph_rollout(
                            config,
                            actor_settings,
                            sandbox,
                            container,
                            task,
                            policy,
                            graph_policies,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                            teaching_hint=hint,
                            image=image,
                            snapshot=snapshot,
                            prepare_commands=profile.get("prepare_commands", []),
                        )
                    elif curated:
                        from gemma4_agent.trajectories.public_curation_rollout import (
                            public_curation_rollout,
                        )

                        if not isinstance(hint, ReferenceSolutionHint) or builder_policy is None:
                            raise ValueError(
                                "Public curation lacks its private selection reference/policy"
                            )
                        generated = await public_curation_rollout(
                            config,
                            actor_settings,
                            sandbox,
                            container,
                            task,
                            policy,
                            builder_policy,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                            teaching_hint=hint,
                        )
                    elif action_guided:
                        from gemma4_agent.trajectories.action_guidance_rollout import (
                            action_guidance_rollout,
                        )

                        if (
                            not isinstance(hint, ReferenceSolutionHint)
                            or builder_policy is None
                            or actor_policy is None
                        ):
                            raise ValueError(
                                "Prospective action guidance lacks its original private policies/reference"
                            )
                        generated = await action_guidance_rollout(
                            config,
                            settings,
                            sandbox,
                            container,
                            task,
                            policy,
                            builder_policy,
                            actor_policy,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                            teaching_hint=hint,
                            action_binding=(
                                "json_proposal_or_read_v1"
                                if source_method == "json_action_guidance_v1"
                                else "current_proposal_v1"
                                if source_method == "bound_action_guidance_v1"
                                else "advisory"
                            ),
                        )
                    elif source_method not in {
                        "joint",
                        "blind_native_v1",
                        "budgeted_blind_native_v1",
                    }:
                        from gemma4_agent.trajectories.teaching_handoff_rollout import (
                            handoff_rollout,
                        )

                        if not isinstance(hint, ReferenceSolutionHint) or builder_policy is None:
                            raise ValueError("Handoff reference type changed")
                        generated = await handoff_rollout(
                            config,
                            settings,
                            sandbox,
                            container,
                            task,
                            policy,
                            builder_policy,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                            teaching_hint=hint,
                            method=source_method,
                        )
                    else:
                        cap: dict[str, Any] = (
                            {}
                            if source_completion_limit is None
                            else {"source_completion_limit": source_completion_limit}
                        )
                        generated = await public_rollout(
                            config,
                            settings,
                            sandbox,
                            container,
                            task,
                            policy,
                            directory,
                            tokenizer,
                            teaching_hint=hint,
                            **cap,
                        )
                    row["solver_error"] = generated["error"]
                    row["usage_complete"] = generated["provider"]["usage_complete"]
                except Exception as exc:
                    row["source_stage_error"] = f"{type(exc).__name__}: {exc}"
                    raise
                finally:
                    try:
                        await asyncio.to_thread(sandbox.stop, container)
                    except Exception as exc:
                        row["source_cleanup_error"] = f"{type(exc).__name__}: {exc}"
                        raise
                check_provider_lineage(directory, generated["provider"])
                if not generated["error"]:
                    messages = json.loads((directory / "messages.json").read_text())
                    tools = json.loads((directory / "declared-tools.json").read_text())
                    if graph_guided:
                        from gemma4_agent.trajectories.process_graph_audit import (
                            audit_process_graph_generation,
                        )

                        if not isinstance(hint, ReferenceSolutionHint) or graph_policies is None:
                            raise ValueError(
                                "Graph source binding changed before independent audit"
                            )
                        proof = audit_process_graph_generation(
                            config,
                            actor_settings,
                            task,
                            policy,
                            graph_policies,
                            hint,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                        )
                        write_json(directory / "process-graph-audit.json", proof)
                    elif curated:
                        from gemma4_agent.trajectories.public_curation_rollout import (
                            audit_public_curation_generation,
                        )

                        if not isinstance(hint, ReferenceSolutionHint) or builder_policy is None:
                            raise ValueError("Public curation binding changed before source audit")
                        proof = audit_public_curation_generation(
                            config,
                            actor_settings,
                            task,
                            policy,
                            builder_policy,
                            hint,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                        )
                        write_json(directory / "public-curation-audit.json", proof)
                    elif action_guided:
                        from gemma4_agent.trajectories.action_guidance_rollout import (
                            audit_guided_action_generation,
                        )

                        if (
                            not isinstance(hint, ReferenceSolutionHint)
                            or builder_policy is None
                            or actor_policy is None
                        ):
                            raise ValueError(
                                "Prospective guidance binding changed before source audit"
                            )
                        proof = audit_guided_action_generation(
                            config,
                            settings,
                            task,
                            policy,
                            builder_policy,
                            actor_policy,
                            hint,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                            action_binding=(
                                "json_proposal_or_read_v1"
                                if source_method == "json_action_guidance_v1"
                                else "current_proposal_v1"
                                if source_method == "bound_action_guidance_v1"
                                else "advisory"
                            ),
                        )
                        write_json(directory / "action-guidance-audit.json", proof)
                    elif source_method not in {
                        "joint",
                        "blind_native_v1",
                        "budgeted_blind_native_v1",
                    }:
                        from gemma4_agent.trajectories.teaching_handoff_rollout import (
                            audit_handoff_generation,
                        )

                        if not isinstance(hint, ReferenceSolutionHint) or builder_policy is None:
                            raise ValueError("Handoff reference type changed before audit")
                        proof = audit_handoff_generation(
                            config,
                            settings,
                            task,
                            policy,
                            builder_policy,
                            hint,
                            directory,
                            tokenizer,
                            teacher_tokenizer,
                            method=source_method,
                        )
                        write_json(directory / "handoff-audit.json", proof)
                    else:
                        check_generation_lineage(
                            directory,
                            messages,
                            tools,
                            policy,
                            task,
                            settings,
                            config=config,
                            teaching_hint=hint,
                            source_completion_limit=source_completion_limit,
                        )
                    encoded = encode_natural(
                        tokenizer, messages, tools, config, generated["tool_wall_s"]
                    )
                    row.update(complete_online_path=True, student_budget=encoded["budget"])
                patch = directory / "patch.diff"
                if not patch.exists() or not patch.read_bytes().strip():
                    patch = directory / "workspace.diff"
                row["partial_or_invalid_trace"] = not row["complete_online_path"]
                if patch.exists() and patch.read_bytes().strip():
                    native = await asyncio.to_thread(
                        verify,
                        sandbox,
                        image,
                        snapshot,
                        task,
                        evaluator,
                        evidence,
                        patch,
                        directory / "native-verification",
                    )
                    row.update(
                        native_passed=native["passed"],
                        native_checked=True,
                        native_wall_s=native.get("wall_s"),
                        patch_sha256=digest(patch),
                    )
                if row["complete_online_path"] and row["native_passed"]:
                    result["first_complete_budget_native_attempt"] = attempt
                    break
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["exception_traceback"] = traceback.format_exc()
            finally:
                row["wall_s"] = time.monotonic() - attempt_started
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["exception_traceback"] = traceback.format_exc()
    finally:
        if sandbox is not None:
            for container in list(sandbox.containers):
                try:
                    await asyncio.to_thread(sandbox.stop, container)
                except Exception as exc:
                    result.setdefault("cleanup_errors", []).append(f"{type(exc).__name__}: {exc}")
        result["complete_budget_native"] = "first_complete_budget_native_attempt" in result
        result["native_on_partial_or_invalid_trace"] = any(
            row.get("native_passed") and not row["complete_online_path"]
            for row in result["attempts"]
        )
        result["wall_s"] = time.monotonic() - started
        write_json(output / "result.json", result)
    return result
