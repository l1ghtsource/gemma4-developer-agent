import asyncio
import fcntl
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.agent import (
    context,
    initial_prompt,
    instrument_tools,
    solve,
    student_budget_guidance,
)
from gemma4_agent.trajectories.budgets import check_limits, gemma_messages, training_encoding
from gemma4_agent.trajectories.compression import compression_request, parse_plan
from gemma4_agent.trajectories.contracts import CollectionConfig, digest, write_json
from gemma4_agent.trajectories.provider import compress
from gemma4_agent.trajectories.recovery import finish_task_checkpoint
from gemma4_agent.trajectories.sandbox import NativeSandbox, execute_plan
from gemma4_agent.trajectories.verifier import read_patch, verify


def validate_inputs(root: Path) -> tuple[CollectionConfig, dict[str, Any]]:
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in [
        ("config.json", manifest["config_sha256"]),
        ("tasks.jsonl", manifest["tasks_sha256"]),
        ("evaluator/tasks.jsonl", manifest["evaluator_tasks_sha256"]),
    ]:
        if digest(root / name) != expected:
            raise ValueError("Frozen input changed: " + name)
    for name, expected in manifest.get("policy_hashes", {}).items():
        if digest(root / "policy" / name) != expected:
            raise ValueError("Frozen policy changed: " + name)
    return CollectionConfig.model_validate_json((root / "config.json").read_text()), manifest


async def collect_task(root: Path, task: dict[str, Any]) -> dict[str, Any]:
    config, manifest = validate_inputs(root)
    if config.mode == "reference_guided":
        from gemma4_agent.trajectories.guided import collect_reference_task

        return await collect_reference_task(root, task, config, manifest)
    iid = task["instance_id"]
    output = root / "artifacts" / iid
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "result.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text())
    binding = manifest["bindings"][iid]
    snapshot, evidence = Path(binding["snapshot"]), Path(binding["evidence"])
    if (
        digest(snapshot) != binding["snapshot_sha256"]
        or digest(evidence / "verification.json") != binding["verification_sha256"]
    ):
        raise ValueError("Pinned task evidence changed")
    for name, expected in binding.get("evidence_hashes", {}).items():
        if digest(evidence / name) != expected:
            raise ValueError("Pinned environment evidence changed: " + name)
    evaluator = next(
        json.loads(line)
        for line in (root / "evaluator/tasks.jsonl").read_text().splitlines()
        if json.loads(line)["instance_id"] == iid
    )
    profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
    sandbox = NativeSandbox(config.docker_host, digest(root / "manifest.json")[:16])
    result: dict[str, Any] = {"instance_id": iid, "accepted": False, "attempts": []}
    started = time.monotonic()
    try:
        image = await asyncio.to_thread(sandbox.image, evidence)
        alignment = None
        private_teaching = None
        if config.mode == "reference_rollout":
            from gemma4_agent.trajectories.alignment import (
                AlignmentDecision,
                judge_task,
                public_check_command,
            )

            judging = output / "judging"
            if config.version in {"teacher_factory_v6", "teacher_factory_v7"}:
                from gemma4_agent.trajectories.eligibility import judge_eligibility

                judgment = await judge_eligibility(
                    config,
                    sandbox,
                    image,
                    snapshot,
                    task,
                    evaluator["patch"],
                    judging,
                    root / "policy/judging/alignment.md",
                )
            else:
                judgment = (
                    json.loads((judging / "result.json").read_text())
                    if (judging / "result.json").exists()
                    else await judge_task(
                        config,
                        sandbox,
                        image,
                        snapshot,
                        evidence,
                        task,
                        evaluator["patch"],
                        judging,
                        root / "policy/judging/alignment.md",
                    )
                )
            result["judging"] = {
                "accepted": judgment["accepted"],
                "result_sha256": digest(judging / "result.json"),
                "reason": judgment.get("reason")
                or judgment.get("confirmation", {}).get("reason")
                or judgment.get("decision", {}).get("reason"),
                "selected_attempt": judgment["selected_attempt"],
            }
            if not judgment["accepted"]:
                result["skip_reason"] = result["judging"]["reason"] or (
                    "Issue/reference alignment or public reproducer gate failed"
                )
                return result
            alignment = AlignmentDecision.model_validate(judgment["decision"])
            private_teaching = (
                (root / "policy/teaching/reference_rollout.md").read_text()
                + (
                    student_budget_guidance(config)
                    if config.teacher_student_budget_guidance
                    else ""
                )
                + "\n<private_reference>\n"
                + evaluator["patch"]
                + "\n</private_reference>\n"
                + (
                    "Validated issue-only check; run this exact command before editing and after your final edit. Its JSON Boolean results are observations, not expected success:\n"
                    + public_check_command(alignment.check_script)
                    if alignment.check_script
                    else ""
                )
            )
        public_feedback = ""
        allowed_probes: set[str] = set()
        for teacher_attempt in range(config.teacher_attempts):
            long_dir = output / f"teacher-{teacher_attempt}"
            long_dir.mkdir(exist_ok=True)
            solve_file = long_dir / "solve.json"
            if solve_file.exists():
                long = json.loads(solve_file.read_text())
            else:
                container = await asyncio.to_thread(
                    sandbox.start, image, snapshot, task["base_commit"], str(long_dir)
                )
                try:
                    sandbox.prepare(container, profile.get("prepare_commands", []))
                    long = await solve(
                        config,
                        sandbox,
                        container,
                        task,
                        root / "policy/teacher",
                        long_dir,
                        private_teaching=private_teaching
                        + "\nPublic trajectory validation feedback from your previous executed attempt (not native verifier output):\n"
                        + public_feedback
                        if private_teaching and public_feedback
                        else private_teaching,
                    )
                finally:
                    await asyncio.to_thread(sandbox.stop, container)
            attempt: dict[str, Any] = {
                "teacher_attempt": teacher_attempt,
                "solver_error": long["error"],
                "compressions": [],
            }
            result["attempts"].append(attempt)
            try:
                original_verification = long_dir / "verification/result.json"
                verified = (
                    json.loads(original_verification.read_text())
                    if original_verification.exists()
                    else await asyncio.to_thread(
                        verify,
                        sandbox,
                        image,
                        snapshot,
                        task,
                        evaluator,
                        evidence,
                        long_dir / "patch.diff",
                        long_dir / "verification",
                    )
                )
                attempt["verified"] = verified["passed"]
                if (
                    long["error"]
                    or not verified["passed"]
                    or not long["provider"]["usage_complete"]
                ):
                    if config.guarded_file_tools and (long["error"] or "").startswith(
                        "PublicWriteViolation:"
                    ):
                        public_feedback = long["error"]
                    continue
                if alignment is not None:
                    from gemma4_agent.trajectories.contracts import CompactAction, ObservedActions
                    from gemma4_agent.trajectories.evidence_compression import (
                        check_causal_replay,
                        new_check_paths,
                    )

                    ledger = long["rollout"]["executed_tools"]
                    allowed_probes = (
                        new_check_paths(snapshot, ledger)
                        if config.version in {"teacher_factory_v6", "teacher_factory_v7"}
                        else set()
                    )
                    executed_plan = ObservedActions(
                        steps=[
                            CompactAction(tool_name=r["tool"], arguments=r["arguments"])
                            for r in ledger
                        ]
                    )
                    try:
                        check_causal_replay(
                            executed_plan,
                            ledger,
                            read_patch(long_dir / "patch.diff"),
                            alignment,
                            allowed_probes=allowed_probes,
                            require_localization=config.navigation_policy == "search_first",
                            strict_writes=config.guarded_file_tools,
                            guarded_source_edits=config.guarded_source_edits,
                        )
                    except ValueError as exc:
                        if config.version in {"teacher_factory_v6", "teacher_factory_v7"}:
                            public_feedback = str(exc)
                            attempt["public_causal_error"] = public_feedback
                        raise
                    attempt["causal_qualified"] = True
            except Exception as exc:
                attempt["verification_error"] = type(exc).__name__ + ": " + str(exc)
                continue
            if config.compression_preflight and alignment is not None:
                from gemma4_agent.trajectories.evidence_compression import compression_lower_bound

                try:
                    required = compression_lower_bound(
                        long["rollout"]["executed_tools"],
                        alignment,
                        preserve_reads=config.version
                        in {"teacher_factory_v5", "teacher_factory_v6", "teacher_factory_v7"},
                        require_localization=config.navigation_policy == "search_first",
                    )
                except ValueError as exc:
                    public_feedback = str(exc)
                    attempt["compression_preflight"] = {
                        "passed": False,
                        "error": public_feedback,
                        "compressor_calls": 0,
                    }
                    write_json(
                        long_dir / "compression-preflight.json", attempt["compression_preflight"]
                    )
                    continue
                ceiling = min(
                    config.student.tool_calls,
                    config.student.turns - int(config.rationale_mode == "causal_reasoning"),
                    60,
                )
                if len(required) > ceiling:
                    public_feedback = (
                        f"Your successful original needs at least {len(required)} unchanged "
                        f"source/check/recovery/submit actions; the compact student ceiling is {ceiling}. "
                        "In this fresh attempt use focused source windows, avoid duplicate reads "
                        "and unnecessary environment/check detours, and preserve actual source "
                        "before every edit and a successful behavior check after the final edit. "
                        "Do not hide failures or remove necessary evidence."
                    )
                    attempt["compression_preflight"] = {
                        "passed": False,
                        "required_source_indices": required,
                        "minimum_actions": len(required),
                        "maximum_actions": ceiling,
                        "error": public_feedback,
                        "compressor_calls": 0,
                    }
                    write_json(
                        long_dir / "compression-preflight.json", attempt["compression_preflight"]
                    )
                    continue
                if config.compression_command_preflight:
                    from gemma4_agent.trajectories.evidence_compression import (
                        required_command_overruns,
                    )

                    overruns = required_command_overruns(
                        long["rollout"]["executed_tools"], required, config.student.command_seconds
                    )
                    if overruns:
                        public_feedback = (
                            "Mandatory original commands exceeded the student command watchdog "
                            f"({config.student.command_seconds}s) in their actual execution: "
                            + json.dumps(overruns, ensure_ascii=False)
                            + ". This observation does not prove identical future timing, but the "
                            "factory will not repeatedly replay known overruns. In this fresh "
                            "execution use an appropriate bounded targeted test or compact real "
                            "behavior assertions instead of an excessive suite. Preserve real "
                            "assertions and meaningful evidence; do not hide or crop failures."
                        )
                        attempt["compression_preflight"] = {
                            "passed": False,
                            "required_source_indices": required,
                            "original_command_overruns": overruns,
                            "command_seconds": config.student.command_seconds,
                            "future_timing_guaranteed": False,
                            "error": public_feedback,
                            "compressor_calls": 0,
                        }
                        write_json(
                            long_dir / "compression-preflight.json",
                            attempt["compression_preflight"],
                        )
                        continue
            previous_error = ""
            for compression_attempt in range(config.compression_attempts):
                short_dir = long_dir / f"compressed-{compression_attempt}"
                short_dir.mkdir(exist_ok=True)
                compression_result: dict[str, Any] = {"attempt": compression_attempt}
                attempt["compressions"].append(compression_result)
                try:
                    request = compression_request(
                        task["problem_statement"],
                        long["rollout"],
                        long["tools"],
                        config.student,
                        compression_attempt,
                        previous_error,
                    )
                    if alignment is not None:
                        from gemma4_agent.trajectories.evidence_compression import evidence_request

                        request = evidence_request(
                            task["problem_statement"],
                            long["rollout"],
                            long["tools"],
                            config.student,
                            alignment,
                            (root / "policy/compression/evidence.md").read_text(),
                            previous_error,
                            preserve_reads=config.version
                            in {"teacher_factory_v5", "teacher_factory_v6", "teacher_factory_v7"},
                            allowed_probes=allowed_probes,
                            require_localization=config.navigation_policy == "search_first",
                        )
                    (short_dir / "compression_request.json").write_text(
                        json.dumps(request, ensure_ascii=False)
                    )
                    if (short_dir / "plan.txt").exists():
                        text = (short_dir / "plan.txt").read_text()
                        usage = json.loads((short_dir / "usage.json").read_text())
                    else:
                        if alignment is not None:
                            from gemma4_agent.trajectories.provider import structured_call

                            text, usage = await structured_call(config, short_dir, request)
                        else:
                            text, usage = await compress(config, short_dir, request)
                        (short_dir / "plan.txt").write_text(text)
                        write_json(short_dir / "usage.json", usage)
                    proposal = None
                    if alignment is not None:
                        from gemma4_agent.trajectories.evidence_compression import (
                            compile_evidence_selection,
                        )

                        plan, proposal = compile_evidence_selection(
                            text,
                            long["rollout"]["executed_tools"],
                            {t["function"]["name"] for t in long["tools"]},
                            config.student,
                            alignment,
                            preserve_reads=config.version
                            in {"teacher_factory_v5", "teacher_factory_v6", "teacher_factory_v7"},
                            require_localization=config.navigation_policy == "search_first",
                        )
                        write_json(short_dir / "evidence-plan.json", proposal.model_dump())
                    else:
                        plan = parse_plan(
                            text,
                            {tool["function"]["name"] for tool in long["tools"]},
                            config.student,
                        )
                    if config.rationale_mode in {"actions_only", "causal_reasoning"}:
                        from gemma4_agent.trajectories.evidence_compression import action_targets

                        if proposal is None:
                            raise ValueError("Actions-only targets require real original lineage")
                        write_json(short_dir / "selected-plan.json", plan.model_dump())
                        write_json(short_dir / "selected-evidence-plan.json", proposal.model_dump())
                        plan = action_targets(plan)
                        proposal = proposal.model_copy(
                            update={"steps": plan.steps, "final": plan.final}
                        )
                        write_json(short_dir / "evidence-plan.json", proposal.model_dump())
                    write_json(short_dir / "plan.json", plan.model_dump())
                    container = await asyncio.to_thread(
                        sandbox.start, image, snapshot, task["base_commit"], str(short_dir)
                    )
                    try:
                        sandbox.prepare(container, profile.get("prepare_commands", []))
                        ctx = context(config, sandbox, container, task, short_dir, teacher=False)
                        messages = [
                            {
                                "role": "system",
                                "content": (root / "policy/student/prompts/system.md").read_text(),
                            },
                            {"role": "user", "content": initial_prompt(task, ctx)},
                        ]
                        expected_errors = None
                        command_failures = None
                        if proposal is not None:
                            from gemma4_agent.trajectories.evidence_compression import (
                                expected_command_failures,
                                expected_replay_errors,
                            )

                            expected_errors = expected_replay_errors(
                                long["rollout"]["executed_tools"], proposal
                            )
                            if config.compression_command_errors:
                                command_failures = expected_command_failures(
                                    long["rollout"]["executed_tools"], proposal
                                )
                        observations, seconds = execute_plan(
                            plan.steps,
                            instrument_tools(
                                ctx,
                                short_dir,
                                guarded_file_tools=config.guarded_file_tools,
                                guarded_source_edits=config.guarded_source_edits,
                            ),
                            messages,
                            expected_errors=expected_errors,
                            expected_command_failures=command_failures,
                        )
                        if not ctx.patch_submitted or not ctx.submitted_patch:
                            raise ValueError("Replay did not submit a nonempty production patch")
                        if plan.final and config.rationale_mode == "selection":
                            messages.append({"role": "assistant", "content": plan.final})
                        write_json(short_dir / "messages.json", messages)
                        write_json(short_dir / "observations.json", observations)
                        (short_dir / "patch.diff").write_text(ctx.submitted_patch)
                    finally:
                        await asyncio.to_thread(sandbox.stop, container)
                    if config.rationale_mode == "causal_reasoning":
                        from gemma4_agent.trajectories.causal_reasoning import generate_reasoning
                        from gemma4_agent.trajectories.prefix_generation import annotated_messages

                        if proposal is None:
                            raise ValueError("Reasoning requires original action lineage")
                        write_json(short_dir / "selected-messages.json", messages)
                        fresh_ledger = [
                            json.loads(line)
                            for line in (short_dir / "tools.jsonl").read_text().splitlines()
                        ]
                        plan, prefix_verdicts = await generate_reasoning(
                            config,
                            short_dir / "rationale-generation",
                            task["problem_statement"],
                            fresh_ledger,
                            plan,
                            (root / "policy/compression/reasoning.md").read_text(),
                            (root / "policy/compression/reasoning-review.md").read_text(),
                        )
                        proposal = proposal.model_copy(
                            update={"steps": plan.steps, "final": plan.final}
                        )
                        messages = annotated_messages(messages, plan)
                        write_json(short_dir / "plan.json", plan.model_dump())
                        write_json(short_dir / "evidence-plan.json", proposal.model_dump())
                        write_json(short_dir / "messages.json", messages)
                        write_json(short_dir / "prefix-review/result.json", prefix_verdicts)
                    if config.rationale_mode == "prefix_only":
                        from gemma4_agent.trajectories.prefix_generation import (
                            annotated_messages,
                            generate_rationales,
                        )

                        if proposal is None:
                            raise ValueError("Prefix annotation requires original action lineage")
                        write_json(short_dir / "selected-plan.json", plan.model_dump())
                        write_json(short_dir / "selected-evidence-plan.json", proposal.model_dump())
                        write_json(short_dir / "selected-messages.json", messages)
                        fresh_ledger = [
                            json.loads(line)
                            for line in (short_dir / "tools.jsonl").read_text().splitlines()
                        ]
                        plan = await generate_rationales(
                            config,
                            short_dir / "rationale-generation",
                            task["problem_statement"],
                            fresh_ledger,
                            plan,
                            (root / "policy/compression/rationale.md").read_text(),
                        )
                        proposal = proposal.model_copy(
                            update={"steps": plan.steps, "final": plan.final}
                        )
                        messages = annotated_messages(messages, plan)
                        write_json(short_dir / "plan.json", plan.model_dump())
                        write_json(short_dir / "evidence-plan.json", proposal.model_dump())
                        write_json(short_dir / "messages.json", messages)
                    from transformers import AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(
                        config.gemma_tokenizer, local_files_only=True, trust_remote_code=True
                    )
                    if tokenizer is None:
                        raise ValueError("Gemma tokenizer could not be loaded")
                    budget = check_limits(
                        tokenizer, messages, long["tools"], config.student, seconds
                    )
                    write_json(short_dir / "budget.json", budget)
                    compression_result["budget"] = budget
                    if not budget["passed"]:
                        previous_error = "Budget exceeded: " + "; ".join(budget["errors"])
                        continue
                    if alignment is not None:
                        from gemma4_agent.trajectories.evidence_compression import (
                            TraceVerdict,
                            check_causal_replay,
                            require_semantic_acceptance,
                            semantic_review_request,
                        )
                        from gemma4_agent.trajectories.provider import structured_call

                        replay_ledger = [
                            json.loads(line)
                            for line in (short_dir / "tools.jsonl").read_text().splitlines()
                        ]
                        check_causal_replay(
                            plan,
                            replay_ledger,
                            read_patch(short_dir / "patch.diff"),
                            alignment,
                            allowed_probes=allowed_probes,
                            require_localization=config.navigation_policy == "search_first",
                            strict_writes=config.guarded_file_tools,
                            guarded_source_edits=config.guarded_source_edits,
                        )
                        if proposal is None:
                            raise ValueError("Missing compression preservation map")
                        review_config = config
                        if config.rationale_mode == "causal_reasoning":
                            from gemma4_agent.trajectories.causal_reasoning import (
                                reasoning_review_config,
                            )

                            review_config = reasoning_review_config(config)
                        text_review, _ = await structured_call(
                            review_config,
                            short_dir / "semantic-review",
                            semantic_review_request(
                                task["problem_statement"],
                                alignment,
                                long["rollout"]["executed_tools"],
                                gemma_messages(messages),
                                proposal,
                                (root / "policy/compression/review.md").read_text(),
                            ),
                        )
                        verdict = TraceVerdict.model_validate_json(text_review)
                        write_json(short_dir / "semantic-review/result.json", verdict.model_dump())
                        require_semantic_acceptance(verdict)
                        if config.version in {"teacher_factory_v6", "teacher_factory_v7"}:
                            # Fresh independent view, without the first verdict or hidden labels.
                            second_request = semantic_review_request(
                                task["problem_statement"],
                                alignment,
                                long["rollout"]["executed_tools"],
                                gemma_messages(messages),
                                proposal,
                                (root / "policy/compression/review.md").read_text()
                                + (
                                    "\nIndependent critical pass: inspect the causal reasoning as well as commands and real observations. Reject future-result claims, unsupported diagnoses, wrong expected/observed values, superficial action narration and private-answer references. Require the reasoning to explain decisions from the visible prefix and preserve the issue's actual contract; do not invent extra requirements."
                                    if config.rationale_mode == "causal_reasoning"
                                    else "\nIndependent critical pass: inspect actual command arguments, false assertions, fabricated recovery, outside-workspace access, dropped caller/default context and omission dependencies. Do not require explanatory prose or judge-generated public checks. Accept only an educational, genuinely executed action sequence."
                                ),
                            )
                            second_text, _ = await structured_call(
                                review_config, short_dir / "semantic-review-second", second_request
                            )
                            second = TraceVerdict.model_validate_json(second_text)
                            write_json(
                                short_dir / "semantic-review-second/result.json",
                                second.model_dump(),
                            )
                            require_semantic_acceptance(second)
                        from gemma4_agent.trajectories.evidence_compression import (
                            PrefixVerdict,
                            prefix_review_request,
                            require_prefix_acceptance,
                        )

                        prefix_verdicts = []
                        for index in range(
                            0
                            if config.rationale_mode in {"actions_only", "causal_reasoning"}
                            else len(plan.steps) + bool(plan.final)
                        ):
                            text_prefix, _ = await structured_call(
                                config,
                                short_dir / f"prefix-review/step-{index}",
                                prefix_review_request(
                                    task["problem_statement"],
                                    replay_ledger,
                                    plan,
                                    index,
                                    (root / "policy/compression/causal.md").read_text(),
                                ),
                            )
                            prefix = PrefixVerdict.model_validate_json(text_prefix)
                            prefix_verdicts.append(prefix.model_dump())
                            write_json(short_dir / "prefix-review/result.json", prefix_verdicts)
                            require_prefix_acceptance(prefix)
                        if config.rationale_mode == "actions_only":
                            write_json(short_dir / "prefix-review/result.json", [])
                    try:
                        verified = await asyncio.to_thread(
                            verify,
                            sandbox,
                            image,
                            snapshot,
                            task,
                            evaluator,
                            evidence,
                            short_dir / "patch.diff",
                            short_dir / "verification",
                        )
                    except Exception as exc:
                        if alignment is None:
                            raise
                        # Withheld names/expected values and infrastructure diagnostics never enter retries.
                        compression_result["private_verification_error"] = (
                            type(exc).__name__ + ": " + str(exc)
                        )
                        previous_error = ""
                        continue
                    compression_result["verified"] = verified["passed"]
                    if not verified["passed"]:
                        # No hidden test names, outputs or expected values reach the compressor.
                        previous_error = ""
                        continue
                    record = {
                        "instance_id": iid,
                        "repo": task["repo"],
                        "base_commit": task["base_commit"],
                        "messages": gemma_messages(messages),
                        "tools": long["tools"],
                        "budget": budget,
                        "patch_sha256": digest(short_dir / "patch.diff"),
                        "replay_sha256": digest(short_dir / "observations.json"),
                        "verification_sha256": digest(short_dir / "verification/result.json"),
                        "cohort_sha256": digest(root / "manifest.json"),
                        "teacher_attempt": teacher_attempt,
                        "compression_attempt": compression_attempt,
                        "loss_policy": "Assistant messages only; real tool observations are context, never targets",
                        "scope": manifest["isolation_scope"],
                        "teacher_pretraining_overlap_unknown": True,
                        "license_spdx": binding["license"],
                        "teacher_usage_sha256": digest(long_dir / "solve.json"),
                        "compressor_usage_sha256": digest(short_dir / "usage.json"),
                        "encoding": training_encoding(tokenizer, messages, long["tools"]),
                    }
                    if alignment is not None:
                        record.update(
                            mode="reference_rollout",
                            privileged_teacher=True,
                            judging_sha256=digest(output / "judging/result.json"),
                            private_teaching_sha256=digest(long_dir / "private-teaching.txt"),
                            evidence_plan_sha256=digest(short_dir / "evidence-plan.json"),
                            semantic_review_sha256=digest(
                                short_dir / "semantic-review/result.json"
                            ),
                            prefix_review_sha256=digest(short_dir / "prefix-review/result.json"),
                        )
                        if config.rationale_mode in {"prefix_only", "causal_reasoning"}:
                            record["rationale_generation_sha256"] = digest(
                                short_dir / "rationale-generation/result.json"
                            )
                        if config.rationale_mode in {"actions_only", "causal_reasoning"}:
                            record.update(
                                annotation_policy="causal_prefix_reasoning_v7"
                                if config.rationale_mode == "causal_reasoning"
                                else "actions_only_no_reconstructed_reasoning",
                                acceptance_policy="automated_v7_reasoning_no_manual_selection"
                                if config.rationale_mode == "causal_reasoning"
                                else "automated_v6_no_manual_selection",
                                allowed_probe_paths=sorted(allowed_probes),
                                semantic_review_second_sha256=digest(
                                    short_dir / "semantic-review-second/result.json"
                                ),
                            )
                        if config.rationale_mode == "causal_reasoning":
                            from gemma4_agent.trajectories.quality import reasoning_mask_errors

                            record["reasoning_targets"] = True
                            errors = reasoning_mask_errors(record, tokenizer)
                            if errors:
                                raise ValueError(
                                    "Reasoning SFT labels failed: " + "; ".join(errors)
                                )
                    write_json(short_dir / "sft.json", record)
                    result.update(accepted=True, sft=str(short_dir / "sft.json"))
                    break
                except Exception as exc:
                    previous_error = type(exc).__name__ + ": " + str(exc)
                    compression_result["error"] = previous_error
                    write_json(short_dir / "failure.json", {"error": previous_error})
            if result["accepted"]:
                break
            if config.version in {"teacher_factory_v6", "teacher_factory_v7"} and previous_error:
                public_feedback = previous_error
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        finish_task_checkpoint(sandbox, result, checkpoint, started)
    return result


def task_worker(root: str, task: dict[str, Any]) -> dict[str, Any]:
    return asyncio.run(collect_task(Path(root), task))


def export(root: Path) -> dict[str, Any]:
    config, manifest = validate_inputs(root)
    results = []
    rows = []
    for task in map(json.loads, (root / "tasks.jsonl").read_text().splitlines()):
        checkpoint = root / "artifacts" / task["instance_id"] / "result.json"
        if not checkpoint.exists():
            continue
        result = json.loads(checkpoint.read_text())
        results.append(result)
        if result["accepted"]:
            record = json.loads(Path(result["sft"]).read_text())
            if not record["budget"]["passed"]:
                raise ValueError("Attempt to export a rejected trajectory")
            rows.append(record)
    target = root / "sft.jsonl"
    temporary = root / "sft.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(target)
    summary = {
        "schema": "verified_teacher_sft_v1",
        "mode": config.mode,
        "planned": config.tasks,
        "completed": len(results),
        "accepted": len(rows),
        "rejected": len(results) - len(rows),
        "status": "complete" if len(results) == config.tasks else "running",
        "sft_sha256": digest(target),
        "cohort_sha256": digest(root / "manifest.json"),
        "n_families": manifest["n_families"],
        "teacher_success_first_attempt": sum(
            bool(r["attempts"] and r["attempts"][0].get("verified")) for r in results
        ),
        "teacher_success_any_attempt": sum(
            any(a.get("verified") for a in r["attempts"]) for r in results
        ),
        "quality_scope": "Two independent clean verifications of teacher patch and replay patch; fixed 100-task development cohort",
        "runtime_scope": "Gemma tokenizer and virtual L4 estimate; no real L4 certification",
        "failures": [
            {"instance_id": r["instance_id"], "error": r.get("error"), "attempts": r["attempts"]}
            for r in results
            if not r["accepted"]
        ],
    }
    if config.mode == "reference_guided":
        summary.update(
            teacher_success_first_attempt=None,
            teacher_success_any_attempt=None,
            reference_verified_tasks=sum(
                bool(result["attempts"] and result["attempts"][0].get("verified"))
                for result in results
            ),
            guided_plan_first_attempt_success=sum(
                bool(
                    result["accepted"] and result["attempts"][0]["compressions"][0].get("verified")
                )
                for result in results
            ),
            quality_scope="Reference-guided privileged demonstrations, not blind teacher solve quality; fixed100 denominator",
        )
    write_json(root / "status.json", summary)
    return summary


def run_collection(root: Path, limit: int | None = None) -> dict[str, Any]:
    config, _ = validate_inputs(root)
    lock = (root / "controller.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tasks = list(map(json.loads, (root / "tasks.jsonl").read_text().splitlines()))
        if limit is not None:
            tasks = tasks[:limit]
        pending = [
            task
            for task in tasks
            if not (root / "artifacts" / task["instance_id"] / "result.json").exists()
        ]
        with ProcessPoolExecutor(
            max_workers=config.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {pool.submit(task_worker, str(root), task): task for task in pending}
            for future in as_completed(futures):
                result = future.result()
                print(
                    json.dumps(
                        {"instance_id": result["instance_id"], "accepted": result["accepted"]}
                    ),
                    flush=True,
                )
                export(root)
        result = export(root)
        if result["status"] == "complete":
            from gemma4_agent.trajectories.audit import audit_export

            result["audit"] = audit_export(root, require_complete=True)
        return result
    finally:
        lock.close()
