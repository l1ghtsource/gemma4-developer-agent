import asyncio
import gzip
import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.agent import instrument_tools, solve, student_budget_guidance
from gemma4_agent.trajectories.audit import check_provider_lineage, check_verification_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, digest, write_json
from gemma4_agent.trajectories.eligibility import audit_eligibility, judge_eligibility
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    actions_plan,
    check_generation_lineage,
    check_observation_claims,
    check_trajectory_reasoning,
    encode_natural,
    natural_student_messages,
    public_rollout,
    replay_generated,
    review_natural,
)
from gemma4_agent.trajectories.pipeline import validate_inputs
from gemma4_agent.trajectories.sandbox import NativeSandbox
from gemma4_agent.trajectories.teaching_hints import build_teaching_hint, hint_training_method
from gemma4_agent.trajectories.thought_retention import retained_guided_thoughts
from gemma4_agent.trajectories.verifier import read_patch, verify


def audit_review_answer(stage: Path) -> None:
    """A saved critic verdict must be the actual completed provider answer."""
    with gzip.open(stage / "provider.jsonl.gz", "rt") as stream:
        calls = [json.loads(line) for line in stream]
    if (
        len(calls) != 1
        or calls[0]["response"]["choices"][0]["message"].get("content")
        != (stage / "answer.txt").read_text()
    ):
        raise ValueError("Saved semantic verdict differs from actual provider response")


async def generate_private_expert(
    config: CollectionConfig,
    sandbox: NativeSandbox,
    image: str,
    snapshot: Path,
    task: dict[str, Any],
    evaluator: dict[str, Any],
    evidence: Path,
    profile: dict[str, Any],
    policy: Path,
    directory: Path,
) -> bool:
    """Retain one fresh wide-budget expert attempt without passing verifier feedback back."""
    directory.mkdir()
    container = await asyncio.to_thread(
        sandbox.start, image, snapshot, task["base_commit"], str(directory)
    )
    try:
        await asyncio.to_thread(sandbox.prepare, container, profile.get("prepare_commands", []))
        expert = await solve(
            config,
            sandbox,
            container,
            task,
            policy / "teacher",
            directory,
            private_teaching=(policy / "teaching/reference_rollout.md").read_text()
            + student_budget_guidance(config)
            + "\n<private_reference>\n"
            + evaluator["patch"]
            + "\n</private_reference>\n",
        )
    finally:
        await asyncio.to_thread(sandbox.stop, container)
    if expert["error"] or not expert["provider"]["usage_complete"]:
        return False
    check_provider_lineage(directory, expert["provider"])
    verified = await asyncio.to_thread(
        verify,
        sandbox,
        image,
        snapshot,
        task,
        evaluator,
        evidence,
        directory / "patch.diff",
        directory / "verification",
    )
    if not verified["passed"]:
        return False
    check_verification_lineage(directory / "verification", directory / "patch.diff", evidence)
    return True


async def collect_natural_task(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    output: Path,
    policies: Path,
    *,
    diagnostic_expert: Path | None = None,
    diagnostic_only: bool = False,
) -> dict[str, Any]:
    """Filter, establish expert solvability, then collect the declared compact teaching variant."""
    if settings.teaching_mode == "reference_strategy":
        raise ValueError("Strategy guidance is restricted to permanently quarantined diagnostics")
    from transformers import AutoTokenizer

    config, manifest = validate_inputs(root)
    output.mkdir(parents=True, exist_ok=False)
    iid = task["instance_id"]
    binding = manifest["bindings"][iid]
    evidence, snapshot = Path(binding["evidence"]), Path(binding["snapshot"])
    if digest(snapshot) != binding["snapshot_sha256"]:
        raise ValueError("Native base snapshot changed")
    for name, expected in binding.get("evidence_hashes", {}).items():
        if digest(evidence / name) != expected:
            raise ValueError("Pinned native environment changed: " + name)
    evaluator = next(
        row
        for row in map(json.loads, (root / "evaluator/tasks.jsonl").read_text().splitlines())
        if row["instance_id"] == iid
    )
    profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
    if diagnostic_expert is not None and settings.native_preparation_profile != "legacy":
        raise ValueError("Bounded native preparation requires a fresh private expert")
    owner = digest(output.parent.parent / "registration.json")[:16]
    sandbox = NativeSandbox(
        config.docker_host,
        owner,
        preparation=settings.native_preparation_profile,
        preparation_directory=output / "native-preparations"
        if settings.native_preparation_profile != "legacy"
        else None,
    )
    result: dict[str, Any] = {
        "instance_id": iid,
        "accepted": False,
        "diagnostic_only": diagnostic_only or diagnostic_expert is not None,
        "expert_attempts": [],
        "public_attempts": [],
    }
    try:
        image = await asyncio.to_thread(sandbox.image, evidence)
        judgment = await judge_eligibility(
            config,
            sandbox,
            image,
            snapshot,
            task,
            evaluator["patch"],
            output / "judging",
            root / "policy/judging/alignment.md",
        )
        result["eligible"] = judgment["accepted"]
        if not judgment["accepted"]:
            return result
        audit_eligibility(
            output / "judging",
            task["problem_statement"],
            evaluator["patch"],
            judgment,
            (root / "policy/judging/alignment.md").read_text(),
            citations=config.eligibility_citations,
        )
        expert_dir = diagnostic_expert
        if diagnostic_expert is None:
            for attempt in range(config.teacher_attempts):
                directory = output / f"expert-{attempt}"
                row: dict[str, Any] = {"attempt": attempt, "verified": False}
                result["expert_attempts"].append(row)
                try:
                    row["verified"] = await generate_private_expert(
                        config,
                        sandbox,
                        image,
                        snapshot,
                        task,
                        evaluator,
                        evidence,
                        profile,
                        root / "policy",
                        directory,
                    )
                    if row["verified"]:
                        expert_dir = directory
                        break
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    write_json(output / "result.json", result)
            result["expert_verified"] = expert_dir is not None
            if expert_dir is None:
                return result
        else:
            expert_dir = diagnostic_expert
            expert = json.loads((expert_dir / "solve.json").read_text())
            verified = json.loads((expert_dir / "verification/result.json").read_text())
            result["expert_verified"] = bool(
                verified["passed"] and not expert["error"] and expert["provider"]["usage_complete"]
            )
            check_provider_lineage(expert_dir, expert["provider"])
            check_verification_lineage(
                expert_dir / "verification", expert_dir / "patch.diff", evidence
            )
        result["expert_source"] = str(expert_dir)
        if not result["expert_verified"]:
            return result
        if expert_dir is None:
            raise ValueError("Verified expert has no artifact directory")
        hint = build_teaching_hint(task, evaluator["patch"], settings.teaching_mode)
        if hint is not None:
            write_json(output / "teaching-hint.json", hint.model_dump())
        tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
        if tokenizer is None:
            raise ValueError("Gemma tokenizer unavailable")
        policy = (policies / "natural_rollout.md").read_text()
        for attempt in range(settings.public_attempts):
            directory = output / f"public-{attempt}"
            record: dict[str, Any] = {
                "attempt": attempt,
                "accepted": False,
                "completed_stages": [],
            }
            result["public_attempts"].append(record)
            try:
                container = await asyncio.to_thread(
                    sandbox.start, image, snapshot, task["base_commit"], str(directory)
                )
                try:
                    await asyncio.to_thread(
                        sandbox.prepare, container, profile.get("prepare_commands", [])
                    )
                    public = await public_rollout(
                        config,
                        settings,
                        sandbox,
                        container,
                        task,
                        policy,
                        directory,
                        tokenizer,
                        prefix_policy=(policies / "natural_prefix_review.md").read_text(),
                        factual_policy=(policies / "natural_factual_review.md").read_text(),
                        teaching_hint=hint,
                    )
                finally:
                    await asyncio.to_thread(sandbox.stop, container)
                record["solver_error"] = public["error"]
                if public["error"]:
                    continue
                record["completed_stages"].append("generation")
                tools = json.loads((directory / "declared-tools.json").read_text())
                messages = json.loads((directory / "messages.json").read_text())
                check_generation_lineage(
                    directory,
                    messages,
                    tools,
                    policy,
                    task,
                    settings,
                    config=config,
                    prefix_policy=(policies / "natural_prefix_review.md").read_text(),
                    factual_policy=(policies / "natural_factual_review.md").read_text(),
                    teaching_hint=hint,
                )
                check_provider_lineage(directory, public["provider"])
                record["completed_stages"].append("source_lineage")
                ledger = [
                    json.loads(line)
                    for line in (directory / "tools.jsonl").read_text().splitlines()
                ]
                retained, retention = retained_guided_thoughts(messages, settings.thought_retention)
                check_trajectory_reasoning(tokenizer, retained, settings)
                if retention is not None:
                    write_json(directory / "thought-retention.json", retention)
                record["completed_stages"].append("retained_reasoning")
                from gemma4_agent.trajectories.tool_guards import check_argument_guard_ledger

                check_argument_guard_ledger(ledger, tools)
                plan = actions_plan(messages)
                if plan.steps[-1].tool_name != "submit_patch":
                    raise ValueError("Actual public path does not terminate in submit_patch")
                from gemma4_agent.trajectories.alignment import AlignmentDecision
                from gemma4_agent.trajectories.evidence_compression import check_causal_replay

                alignment = AlignmentDecision.model_validate(judgment["decision"])
                check_causal_replay(
                    plan,
                    ledger,
                    read_patch(directory / "patch.diff"),
                    alignment,
                    require_localization=False,
                    strict_writes=True,
                    guarded_source_edits=True,
                    argument_declarations=tools,
                )
                record["completed_stages"].append("source_actions")
                native = await asyncio.to_thread(
                    verify,
                    sandbox,
                    image,
                    snapshot,
                    task,
                    evaluator,
                    evidence,
                    directory / "patch.diff",
                    directory / "verification",
                )
                record["public_native_passed"] = native["passed"]
                if not native["passed"]:
                    continue
                record["completed_stages"].append("source_native")
                replay = directory / "replay"
                replay.mkdir()
                container = await asyncio.to_thread(
                    sandbox.start, image, snapshot, task["base_commit"], str(replay)
                )
                try:
                    await asyncio.to_thread(
                        sandbox.prepare, container, profile.get("prepare_commands", [])
                    )
                    from gemma4_agent.trajectories.agent import context

                    ctx = context(config, sandbox, container, task, replay, teacher=False)
                    fresh, seconds = await asyncio.to_thread(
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
                    if not ctx.patch_submitted or ctx.submitted_patch != read_patch(
                        directory / "patch.diff"
                    ):
                        raise ValueError("Fresh natural replay did not preserve the public patch")
                    (replay / "patch.diff").write_text(ctx.submitted_patch)
                    write_json(replay / "messages.json", fresh)
                    from gemma4_agent.trajectories.tool_guards import check_workspace_writes

                    raw = sandbox.exec(
                        container, "git add -N . && git diff --binary _swegemma_baseline"
                    )
                    if raw.exit_code:
                        raise ValueError("Fresh workspace diff unavailable")
                    (replay / "workspace.diff").write_text(raw.stdout)
                    check_workspace_writes(raw.stdout)
                    ctx.stop_agent_session()
                finally:
                    await asyncio.to_thread(sandbox.stop, container)
                fresh_ledger = [
                    json.loads(line) for line in (replay / "tools.jsonl").read_text().splitlines()
                ]
                check_argument_guard_ledger(fresh_ledger, tools)
                # Export and independent audit share the actual instrumented execution clock.
                # The enclosing replay timer also includes journal serialization overhead.
                seconds = sum(row["wall_s"] for row in fresh_ledger)
                check_causal_replay(
                    plan,
                    fresh_ledger,
                    read_patch(replay / "patch.diff"),
                    alignment,
                    require_localization=False,
                    strict_writes=True,
                    guarded_source_edits=True,
                    argument_declarations=tools,
                )
                record["completed_stages"].append("replay")
                await review_natural(
                    config,
                    task,
                    fresh,
                    directory / "quality",
                    (policies / "natural_prefix_review.md").read_text(),
                    (policies / "natural_trace_review.md").read_text(),
                    evidence_brief=settings.independent_evidence_brief,
                    prefix_scope=settings.independent_prefix_scope,
                    actor_tools=tools
                    if settings.public_review_context == "actor_tools_v1"
                    else None,
                )
                record["completed_stages"].append("trace_quality")
                from gemma4_agent.trajectories.factual_reviews import review_facts

                await review_facts(
                    config,
                    task["problem_statement"],
                    fresh,
                    (policies / "natural_factual_review.md").read_text(),
                    directory / "quality/factual",
                    granularity=settings.factual_review_granularity,
                    assertion_review=settings.independent_assertion_review,
                    evidence_brief=settings.independent_evidence_brief,
                )
                record["completed_stages"].append("factual_quality")
                repeated = await asyncio.to_thread(
                    verify,
                    sandbox,
                    image,
                    snapshot,
                    task,
                    evaluator,
                    evidence,
                    replay / "patch.diff",
                    replay / "verification",
                )
                record["replay_native_passed"] = repeated["passed"]
                if not repeated["passed"]:
                    continue
                record["completed_stages"].append("replay_native")
                sft = encode_natural(tokenizer, fresh, tools, config, seconds)
                record["completed_stages"].append("student_encoding")
                sft.update(
                    instance_id=iid,
                    repo=task["repo"],
                    base_commit=task["base_commit"],
                    expert_guidance_is_private=True,
                    public_generation_reference_access=hint is not None,
                    expert_source=str(expert_dir),
                    expert_patch_sha256=digest(expert_dir / "patch.diff"),
                    expert_verification_sha256=digest(expert_dir / "verification/result.json"),
                    public_attempt=attempt,
                    diagnostic_only=result["diagnostic_only"],
                    cohort_sha256=digest(root / "manifest.json"),
                    patch_sha256=digest(replay / "patch.diff"),
                    license_spdx=binding["license"],
                )
                if hint is not None:
                    sft.update(
                        teaching_mode=settings.teaching_mode,
                        teacher_guidance_sha256=digest(output / "teaching-hint.json"),
                        teacher_only_guidance_removed=True,
                        training_method=hint_training_method(hint),
                    )
                if retention is not None:
                    sft.update(
                        thought_retention=retention,
                        training_method="privileged_reference_whole_thought_omission_v1",
                    )
                if settings.native_preparation_profile != "legacy":
                    from gemma4_agent.trajectories.preparation_receipts import (
                        natural_preparation_provenance,
                    )

                    sft["native_preparation"] = natural_preparation_provenance(
                        output,
                        directory,
                        expert_dir,
                        snapshot,
                        binding["snapshot_sha256"],
                        owner,
                        profile.get("prepare_commands", []),
                        profile=settings.native_preparation_profile,
                    )
                    record["completed_stages"].append("preparation_provenance")
                write_json(directory / "sft.json", sft)
                await asyncio.to_thread(
                    audit_natural_record, root, task, settings, directory, policies
                )
                record["completed_stages"].append("independent_audit")
                result.update(
                    accepted=True, sft=str(directory / "sft.json"), final_independent_audit=True
                )
                record["accepted"] = True
                return result
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                write_json(output / "result.json", result)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            sandbox.close()
        except Exception as exc:
            result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
            result["accepted"] = False
        write_json(output / "result.json", result)
    return result


def audit_natural_record(
    root: Path,
    task: dict[str, Any],
    settings: NaturalSettings,
    directory: Path,
    policies: Path,
    *,
    destination: Path | None = None,
) -> None:
    """Recompute stored model lineage, fresh observations, quality, native verdicts and targets."""
    from transformers import AutoTokenizer

    from gemma4_agent.trajectories.evidence_compression import (
        PrefixVerdict,
        require_prefix_acceptance,
    )
    from gemma4_agent.trajectories.natural import (
        NaturalTraceVerdict,
        require_natural_acceptance,
        review_request,
    )
    from gemma4_agent.trajectories.structured import parse_stage_record

    config, manifest = validate_inputs(root)
    sft = json.loads((directory / "sft.json").read_text())
    binding = manifest["bindings"][task["instance_id"]]
    registration = json.loads((directory.parent.parent.parent / "registration.json").read_text())
    iid = task["instance_id"]
    expected_diagnostic = bool(
        registration["diagnostic_only"] or iid in registration.get("diagnostic_experts", {})
    )
    expected_identity = {
        "instance_id": task["instance_id"],
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "cohort_sha256": digest(root / "manifest.json"),
        "license_spdx": binding["license"],
        "expert_guidance_is_private": True,
        "public_generation_reference_access": settings.teaching_mode != "unassisted",
        "reasoning_targets": True,
        "diagnostic_only": expected_diagnostic,
    }
    for key, expected in expected_identity.items():
        if sft.get(key) != expected:
            raise ValueError("Natural identity or isolation metadata changed: " + key)
    evaluator = next(
        row
        for row in map(json.loads, (root / "evaluator/tasks.jsonl").read_text().splitlines())
        if row["instance_id"] == task["instance_id"]
    )
    hint = build_teaching_hint(task, evaluator["patch"], settings.teaching_mode)
    if hint is not None:
        hint_path = directory.parent / "teaching-hint.json"
        if json.loads(hint_path.read_text()) != hint.model_dump():
            raise ValueError("Private teaching hint differs from original production reference")
        expected_guidance = {
            "teaching_mode": settings.teaching_mode,
            "teacher_guidance_sha256": digest(hint_path),
            "teacher_only_guidance_removed": True,
            "training_method": "privileged_reference_whole_thought_omission_v1"
            if settings.thought_retention != "all"
            else hint_training_method(hint),
        }
        if any(sft.get(key) != value for key, value in expected_guidance.items()):
            raise ValueError("Privileged teaching provenance changed")
    original = json.loads((directory / "messages.json").read_text())
    retained, retention = retained_guided_thoughts(original, settings.thought_retention)
    if retention is not None:
        if (
            sft.get("thought_retention") != retention
            or json.loads((directory / "thought-retention.json").read_text()) != retention
        ):
            raise ValueError("Whole-thought omission differs from original generated fields")
    elif "thought_retention" in sft or (directory / "thought-retention.json").exists():
        raise ValueError("Unregistered whole-thought omission")
    if sft["tools"] != json.loads((directory / "declared-tools.json").read_text()):
        raise ValueError("Public SDK tool declarations changed")
    check_generation_lineage(
        directory,
        original,
        sft["tools"],
        (policies / "natural_rollout.md").read_text(),
        task,
        settings,
        config=config,
        prefix_policy=(policies / "natural_prefix_review.md").read_text(),
        factual_policy=(policies / "natural_factual_review.md").read_text(),
        teaching_hint=hint,
    )
    check_provider_lineage(
        directory, json.loads((directory / "solve.json").read_text())["provider"]
    )
    replay = directory / "replay"
    fresh = json.loads((replay / "messages.json").read_text())
    expected_student, expected_normalization = natural_student_messages(fresh)
    if (
        sft["messages"] != expected_student
        or sft["normalization"] != expected_normalization
        or [m for m in fresh if m["role"] != "tool"] != [m for m in retained if m["role"] != "tool"]
    ):
        raise ValueError("Replay rewrote generated model text or actions")
    ledger = [json.loads(line) for line in (replay / "tools.jsonl").read_text().splitlines()]
    original_ledger = [
        json.loads(line) for line in (directory / "tools.jsonl").read_text().splitlines()
    ]
    from gemma4_agent.trajectories.alignment import AlignmentDecision
    from gemma4_agent.trajectories.evidence_compression import check_causal_replay
    from gemma4_agent.trajectories.tool_guards import check_workspace_writes

    judging = directory.parent / "judging"
    judgment = json.loads((judging / "result.json").read_text())
    if not judgment["accepted"]:
        raise ValueError("Natural record has no accepted eligibility judgment")
    audit_eligibility(
        judging,
        task["problem_statement"],
        evaluator["patch"],
        judgment,
        (root / "policy/judging/alignment.md").read_text(),
        citations=config.eligibility_citations,
    )
    alignment = AlignmentDecision.model_validate(judgment["decision"])
    from gemma4_agent.trajectories.tool_guards import check_argument_guard_ledger

    check_argument_guard_ledger(original_ledger, sft["tools"])
    check_argument_guard_ledger(ledger, sft["tools"])
    plan = actions_plan(original)
    for stage, stage_ledger in [(directory, original_ledger), (replay, ledger)]:
        check_causal_replay(
            plan,
            stage_ledger,
            read_patch(stage / "patch.diff"),
            alignment,
            require_localization=False,
            strict_writes=True,
            guarded_source_edits=True,
            argument_declarations=sft["tools"],
        )
        check_workspace_writes((stage / "workspace.diff").read_text())
    observations = [m for m in fresh if m["role"] == "tool"]
    if len(ledger) != len(observations) or any(
        json.loads(m["content"]) != row["result"]
        for m, row in zip(observations, ledger, strict=True)
    ):
        raise ValueError("Fresh observations are not actual executor results")
    if sft["patch_sha256"] != digest(replay / "patch.diff") or digest(
        replay / "patch.diff"
    ) != digest(directory / "patch.diff"):
        raise ValueError("Natural replay patch lineage changed")
    evidence = Path(manifest["bindings"][task["instance_id"]]["evidence"])
    expert = Path(sft["expert_source"])
    reused = registration.get("diagnostic_experts", {}).get(iid)
    if reused:
        if expert != Path(reused):
            raise ValueError("Natural expert differs from its diagnostic registration")
    elif expert.parent != directory.parent or expert.name not in {
        f"expert-{attempt}" for attempt in range(config.teacher_attempts)
    }:
        raise ValueError("Natural expert is outside its registered task attempts")
    if sft["expert_patch_sha256"] != digest(expert / "patch.diff") or sft[
        "expert_verification_sha256"
    ] != digest(expert / "verification/result.json"):
        raise ValueError("Natural private expert lineage changed")
    if settings.native_preparation_profile != "legacy":
        from gemma4_agent.trajectories.preparation_receipts import (
            natural_preparation_provenance,
        )

        if reused:
            raise ValueError("Bounded native preparation cannot reuse a legacy private expert")
        profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
        expected = natural_preparation_provenance(
            directory.parent,
            directory,
            expert,
            Path(binding["snapshot"]),
            binding["snapshot_sha256"],
            digest(directory.parent.parent.parent / "registration.json")[:16],
            profile.get("prepare_commands", []),
            profile=settings.native_preparation_profile,
        )
        if sft.get("native_preparation") != expected:
            raise ValueError("Natural preparation provenance changed")
    elif "native_preparation" in sft:
        raise ValueError("Unregistered bounded native preparation provenance")
    expert_solve = json.loads((expert / "solve.json").read_text())
    if expert_solve["error"] or not expert_solve["provider"]["usage_complete"]:
        raise ValueError("Natural record has an unfinished private expert")
    check_provider_lineage(expert, expert_solve["provider"])
    from gemma4_agent.trajectories.factual_reviews import audit_facts
    from gemma4_agent.trajectories.factual_stage import audit_grounded_stage

    factual = directory / "quality/factual"
    audit_facts(
        config,
        task["problem_statement"],
        fresh,
        (policies / "natural_factual_review.md").read_text(),
        factual,
        granularity=settings.factual_review_granularity,
        assertion_review=settings.independent_assertion_review,
        evidence_brief=settings.independent_evidence_brief,
    )
    check_verification_lineage(expert / "verification", expert / "patch.diff", evidence)
    for path in [directory, replay]:
        check_verification_lineage(path / "verification", path / "patch.diff", evidence)
    for index, message in enumerate(fresh):
        if message["role"] != "assistant":
            continue
        check_observation_claims(fresh[:index], message)
        stage = directory / "quality" / f"prefix-{index}"
        expected = review_request(
            task["problem_statement"],
            fresh,
            (policies / "natural_prefix_review.md").read_text(),
            prefix_index=index,
            actor_tools=sft["tools"]
            if settings.public_review_context == "actor_tools_v1"
            else None,
        )
        audit_grounded_stage(
            config,
            expected,
            fresh,
            stage,
            message_index=index,
            evidence_brief=settings.independent_evidence_brief,
            prefix_scope=settings.independent_prefix_scope,
        )
        require_prefix_acceptance(
            parse_stage_record(PrefixVerdict, (stage / "answer.txt").read_text())
        )
    for repeat in range(2):
        stage = directory / "quality" / f"complete-{repeat}"
        expected = review_request(
            task["problem_statement"],
            fresh,
            (policies / "natural_trace_review.md").read_text(),
            actor_tools=sft["tools"]
            if settings.public_review_context == "actor_tools_v1"
            else None,
        )
        audit_grounded_stage(
            config,
            expected,
            fresh,
            stage,
            message_index=len(fresh) - 1,
            evidence_brief=settings.independent_evidence_brief,
        )
        require_natural_acceptance(
            parse_stage_record(NaturalTraceVerdict, (stage / "answer.txt").read_text()),
            task["problem_statement"],
            fresh,
        )
    tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
    check_trajectory_reasoning(tokenizer, original, settings)
    check_trajectory_reasoning(tokenizer, fresh, settings)
    recalculated = encode_natural(
        tokenizer, fresh, sft["tools"], config, sum(row["wall_s"] for row in ledger)
    )
    for key in ["encoding", "budget", "annotation_policy", "normalization"]:
        if recalculated[key] != sft[key]:
            raise ValueError("Natural budget or labels changed: " + key)
    write_json(
        destination or directory / "independent-audit.json",
        {
            "accepted": True,
            "sft_sha256": digest(directory / "sft.json"),
            "public_reasoning_generated_online": settings.teaching_mode == "unassisted",
            "reasoning_generated_online": True,
            "teaching_mode": settings.teaching_mode,
            "manual_selection": False,
            "gemma_quality_established": False,
            "real_l4_qualified": False,
        },
    )
