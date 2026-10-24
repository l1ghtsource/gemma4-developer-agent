import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.guided_diagnostics import (
    diagnose_guided_native_task,
    require_guided_diagnostic_settings,
)
from gemma4_agent.trajectories.native_preparation import NativePreparationProfile
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.sandbox import SnapshotExtractionProfile
from gemma4_agent.trajectories.thought_retention import ThoughtRetention

QUALITY_PROFILES: tuple[ThoughtRetention, ...] = ("all", "omit_private_narration_v1")


async def review_fresh_variant(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    source: Path,
    retention_profile: ThoughtRetention | Literal["causal_whole_field_v1"],
    native_preparation: NativePreparationProfile,
    *,
    causal_selection: Path | None = None,
    native_extraction: SnapshotExtractionProfile = "data_v1",
) -> dict[str, Any]:
    """Measure replay and critic behavior on one new projection, without training admission."""
    from transformers import AutoTokenizer

    from gemma4_agent.trajectories.agent import context, instrument_tools
    from gemma4_agent.trajectories.factual_reviews import review_facts
    from gemma4_agent.trajectories.natural import (
        check_trajectory_reasoning,
        encode_natural,
        replay_generated,
        review_natural,
    )
    from gemma4_agent.trajectories.pipeline import validate_inputs
    from gemma4_agent.trajectories.sandbox import NativeSandbox
    from gemma4_agent.trajectories.thought_retention import retained_guided_thoughts
    from gemma4_agent.trajectories.tool_guards import check_argument_guard_ledger
    from gemma4_agent.trajectories.verifier import read_patch, verify

    output.mkdir(parents=True, exist_ok=False)
    row: dict[str, Any] = {
        "profile": retention_profile,
        "accepted": False,
        "training_qualified": False,
        "started": True,
        "replay_completed": False,
        "replay_native_passed": False,
        "trace_review_passed": False,
        "factual_review_passed": False,
        "student_encoding_passed": False,
    }
    sandbox = None
    try:
        config, manifest = validate_inputs(root)
        binding = manifest["bindings"][task["instance_id"]]
        evidence, snapshot = Path(binding["evidence"]), Path(binding["snapshot"])
        if digest(snapshot) != binding["snapshot_sha256"]:
            raise ValueError("Pinned diagnostic snapshot changed")
        profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
        evaluator = next(
            value
            for value in map(json.loads, (root / "evaluator/tasks.jsonl").read_text().splitlines())
            if value["instance_id"] == task["instance_id"]
        )
        messages = json.loads((source / "messages.json").read_text())
        tools = json.loads((source / "declared-tools.json").read_text())
        ledger = list(map(json.loads, (source / "tools.jsonl").read_text().splitlines()))
        if retention_profile == "causal_whole_field_v1":
            from gemma4_agent.trajectories.causal_retention_stage import audit_causal_retention

            if causal_selection is None:
                raise ValueError(
                    "Causal thought projection requires its original selection journal"
                )
            retained, omission = audit_causal_retention(
                config,
                task,
                messages,
                causal_selection,
                source_policy=(policies / "natural_rollout.md").read_text(),
                selector_policy=(policies / "causal_thought_retention.md").read_text(),
            )
        else:
            if causal_selection is not None:
                raise ValueError("Legacy thought projection cannot consume a causal selection")
            retained, omission = retained_guided_thoughts(messages, retention_profile)
        tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
        check_trajectory_reasoning(tokenizer, retained, settings)
        write_json(output / "projection.json", {"profile": retention_profile, "omission": omission})
        owner = digest(source.parent.parent.parent / "registration.json")[:16]
        sandbox = NativeSandbox(
            config.docker_host,
            owner,
            preparation=native_preparation,
            preparation_directory=output / "native-preparations"
            if native_preparation != "legacy"
            else None,
            **({"extraction_profile": native_extraction} if native_extraction != "data_v1" else {}),
        )
        image = await asyncio.to_thread(sandbox.image, evidence)
        replay = output / "replay"
        replay.mkdir()
        container = await asyncio.to_thread(
            sandbox.start, image, snapshot, task["base_commit"], str(replay)
        )
        try:
            await asyncio.to_thread(sandbox.prepare, container, profile.get("prepare_commands", []))
            ctx = context(config, sandbox, container, task, replay, teacher=False)
            fresh, _ = await asyncio.to_thread(
                replay_generated,
                retained,
                instrument_tools(
                    ctx,
                    replay,
                    guarded_file_tools=True,
                    guarded_source_edits=True,
                    guarded_arguments=True,
                ),
                ledger,
            )
            if not ctx.patch_submitted or ctx.submitted_patch != read_patch(source / "patch.diff"):
                raise ValueError("Diagnostic replay changed the original submitted patch")
            (replay / "patch.diff").write_text(ctx.submitted_patch)
            write_json(replay / "messages.json", fresh)
            ctx.stop_agent_session()
        finally:
            await asyncio.to_thread(sandbox.stop, container)
        fresh_ledger = list(map(json.loads, (replay / "tools.jsonl").read_text().splitlines()))
        check_argument_guard_ledger(fresh_ledger, tools)
        row["replay_completed"] = True
        seconds = sum(value["wall_s"] for value in fresh_ledger)
        encoded = encode_natural(tokenizer, fresh, tools, config, seconds)
        row.update(student_encoding_passed=True, student_budget=encoded["budget"])
        del encoded
        native = await asyncio.to_thread(
            verify,
            sandbox,
            image,
            snapshot,
            task,
            evaluator,
            evidence,
            replay / "patch.diff",
            output / "native-verification",
        )
        row["replay_native_passed"] = native["passed"]
        # Diagnostic stages remain independent: one refusal does not hide another stage's cost.
        try:
            await review_natural(
                config,
                task,
                fresh,
                output / "quality",
                (policies / "natural_prefix_review.md").read_text(),
                (policies / "natural_trace_review.md").read_text(),
                evidence_brief=True,
                prefix_scope=True,
                actor_tools=tools if settings.public_review_context == "actor_tools_v1" else None,
            )
            row["trace_review_passed"] = True
        except Exception as exc:
            row["trace_review_error"] = f"{type(exc).__name__}: {exc}"
        try:
            await review_facts(
                config,
                task["problem_statement"],
                fresh,
                (policies / "natural_factual_review.md").read_text(),
                output / "quality/factual",
                granularity="message",
                assertion_review=True,
                evidence_brief=True,
            )
            row["factual_review_passed"] = True
        except Exception as exc:
            row["factual_review_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if sandbox is not None:
            try:
                await asyncio.to_thread(sandbox.close)
            except Exception as exc:
                row["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        row["all_measured_checks_passed"] = not row.get("cleanup_error") and all(
            row[key]
            for key in [
                "replay_completed",
                "replay_native_passed",
                "trace_review_passed",
                "factual_review_passed",
                "student_encoding_passed",
            ]
        )
        write_json(output / "result.json", row)
    return row


async def diagnose_guided_quality_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    *,
    native_preparation: NativePreparationProfile = "bounded_native_v1",
) -> dict[str, Any]:
    """Generate fresh raw data and compare two projections; never reopen historical paths."""
    if settings.teaching_mode != "reference_solution":
        raise ValueError("Quality diagnostics require full-reference teaching and a new task path")
    return await _diagnose_fresh_quality(
        root, task, settings, output, policies, QUALITY_PROFILES, native_preparation
    )


async def diagnose_guidance_quality_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    *,
    native_preparation: NativePreparationProfile = "bounded_native_v1",
) -> dict[str, Any]:
    """Measure fresh guidance strength with all original thoughts and no record admission."""
    if settings.teaching_mode not in {"reference_solution", "reference_strategy"}:
        raise ValueError("Guidance comparison requires full reference or generated strategy")
    return await _diagnose_fresh_quality(
        root, task, settings, output, policies, ("all",), native_preparation
    )


async def _diagnose_fresh_quality(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    profiles: tuple[ThoughtRetention, ...],
    native_preparation: NativePreparationProfile,
) -> dict[str, Any]:
    require_guided_diagnostic_settings(settings)
    if output.exists():
        raise ValueError("Quality diagnostics require a new task path")
    source = await diagnose_guided_native_task(
        root, task, settings, output, policies, native_preparation=native_preparation
    )
    result: dict[str, Any] = {
        "schema": "quarantined_guided_quality_diagnostic_v1",
        "instance_id": task["instance_id"],
        "teaching_mode": settings.teaching_mode,
        "diagnostic_only": True,
        "accepted": False,
        "training_qualified": False,
        "no_sft_export": True,
        "no_later_promotion": True,
        "private_expert_and_eligibility_unassessed": True,
        "full_qualification_gates_not_waived": True,
        "source": source,
        "variants": [],
    }
    selected = source.get("first_complete_budget_native_attempt")
    if selected is not None:
        directory = output / f"attempt-{selected}"
        source_hashes = {str(p): digest(p) for p in directory.rglob("*") if p.is_file()}
        for profile in profiles:
            try:
                async with asyncio.timeout(1800):
                    variant = await review_fresh_variant(
                        root,
                        task,
                        settings,
                        output / "variants" / profile,
                        policies,
                        directory,
                        profile,
                        native_preparation,
                    )
            except Exception as exc:
                variant = {
                    "profile": profile,
                    "started": True,
                    "accepted": False,
                    "training_qualified": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            variant.update(profile=profile, accepted=False, training_qualified=False)
            result["variants"].append(variant)
        if source_hashes != {str(p): digest(p) for p in directory.rglob("*") if p.is_file()}:
            raise ValueError("Quality measurement modified original generated artifacts")
        result["original_source_hashes"] = source_hashes
    else:
        result["variants"] = [
            {
                "profile": profile,
                "started": False,
                "reason": "No complete budget/native source path",
            }
            for profile in profiles
        ]
    write_json(output / "quality-diagnostic.json", result)
    return result
