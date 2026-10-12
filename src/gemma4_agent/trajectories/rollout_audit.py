import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.alignment import (
    AlignmentConfirmation,
    AlignmentDecision,
    check_differential,
    validate_alignment,
)
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactAction,
    ObservedActions,
    digest,
)
from gemma4_agent.trajectories.evidence_compression import (
    EvidenceTraceVerdict,
    PrefixVerdict,
    TraceVerdict,
    check_causal_replay,
    compile_evidence_selection,
    expected_command_failures,
    expected_replay_errors,
    new_check_paths,
    prefix_review_request,
    require_prefix_acceptance,
    require_semantic_acceptance,
    require_semantic_evidence,
    semantic_review_request,
)


def audit_rollout_record(
    root: Path,
    task: dict[str, Any],
    record: dict[str, Any],
    long_dir: Path,
    short_dir: Path,
    config: CollectionConfig,
) -> None:
    """Recheck the three-stage contract separately from the inference producer."""
    from gemma4_agent.trajectories.audit import check_provider_lineage

    judging = long_dir.parent / "judging"
    for path, key in (
        (judging / "result.json", "judging_sha256"),
        (long_dir / "private-teaching.txt", "private_teaching_sha256"),
        (short_dir / "evidence-plan.json", "evidence_plan_sha256"),
        (short_dir / "semantic-review/result.json", "semantic_review_sha256"),
        (short_dir / "prefix-review/result.json", "prefix_review_sha256"),
    ):
        if digest(path) != record[key]:
            raise ValueError("Three-stage quality provenance changed")
    judgment = json.loads((judging / "result.json").read_text())
    alignment = AlignmentDecision.model_validate(judgment["decision"])
    selected = judging / f"attempt-{judgment['selected_attempt']}"
    if config.structured_output == "json_schema":
        from gemma4_agent.trajectories.structured import check_structured_request

        stages = [selected / "proposal", short_dir]
        if config.review_binding_attempts == 1:
            stages.append(short_dir / "semantic-review")
        if (selected / "confirmation").exists():
            stages.append(selected / "confirmation")
        if config.version == "teacher_factory_v6" and config.review_binding_attempts == 1:
            stages.append(short_dir / "semantic-review-second")
        for stage in stages:
            check_structured_request(stage, config)
    patch = (judging / "production.diff").read_text()
    inputs = json.loads((judging / "inputs.json").read_text())
    evaluator = next(
        row
        for row in map(json.loads, (root / "evaluator/tasks.jsonl").read_text().splitlines())
        if row["instance_id"] == task["instance_id"]
    )
    if (
        not judgment["accepted"]
        or inputs["original_issue"] != task["problem_statement"]
        or inputs["production_patch"] != patch
        or evaluator["patch"] != patch
        or digest(judging / "production.diff") != judgment["production_patch_sha256"]
    ):
        raise ValueError("Issue/patch judgment input or acceptance changed")
    if config.version == "teacher_factory_v6":
        from gemma4_agent.trajectories.eligibility import audit_eligibility

        audit_eligibility(
            judging,
            task["problem_statement"],
            patch,
            judgment,
            (root / "policy/judging/alignment.md").read_text(),
            citations=config.eligibility_citations,
        )
    else:
        validate_alignment(alignment, task["problem_statement"], patch)
        if (selected / "public_check.py").read_text() != alignment.check_script:
            raise ValueError("Executed public check differs from declared issue assertions")
        confirmation = AlignmentConfirmation.model_validate(judgment["confirmation"])
        if confirmation.decision != "accept" or confirmation.problems:
            raise ValueError("Judge confirmation did not approve original acceptance criteria")
        if judgment["versions"] != json.loads((selected / "probes.json").read_text()):
            raise ValueError("Public behavior evidence changed")
        check_differential(judgment["versions"], alignment.requirements)
        if (
            AlignmentDecision.model_validate_json((selected / "proposal/answer.txt").read_text())
            != alignment
            or AlignmentConfirmation.model_validate_json(
                (selected / "confirmation/answer.txt").read_text()
            )
            != confirmation
        ):
            raise ValueError("Judgment differs from original provider answers")
        for stage in (selected / "proposal", selected / "confirmation"):
            check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
    if config.review_binding_attempts == 1:
        stage = short_dir / "semantic-review"
        check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
    else:
        for name, key in (
            ("semantic-review", "semantic_review_binding_sha256"),
            ("semantic-review-second", "semantic_review_second_binding_sha256"),
        ):
            if digest(short_dir / name / "binding-attempts.json") != record[key]:
                raise ValueError("Binding review lineage changed")
    solve = json.loads((long_dir / "solve.json").read_text())
    if config.teacher_student_budget_guidance:
        from gemma4_agent.trajectories.agent import student_budget_guidance

        if student_budget_guidance(config) not in (long_dir / "private-teaching.txt").read_text():
            raise ValueError("Initial teacher student-budget guidance changed or was absent")
    ledger = solve["rollout"]["executed_tools"]
    if config.compression_command_preflight:
        from gemma4_agent.trajectories.evidence_compression import (
            compression_lower_bound,
            required_command_overruns,
        )

        required = compression_lower_bound(
            ledger,
            alignment,
            preserve_reads=config.version in {"teacher_factory_v5", "teacher_factory_v6"},
            require_localization=config.navigation_policy == "search_first",
            retention=config.compression_retention,
        )
        if required_command_overruns(ledger, required, config.student.command_seconds):
            raise ValueError(
                "Original mandatory command violated the declared observed-cost preflight"
            )
    if config.guarded_file_tools:
        from gemma4_agent.trajectories.tool_guards import check_workspace_writes

        workspace_patch = long_dir / "workspace.diff"
        if digest(workspace_patch) != solve.get("workspace_patch_sha256"):
            raise ValueError("Unfiltered original workspace evidence changed")
        check_workspace_writes(workspace_patch.read_text())
    if ledger != [json.loads(line) for line in (long_dir / "tools.jsonl").read_text().splitlines()]:
        raise ValueError("Teacher ledger differs from saved original")
    manifest = json.loads((root / "manifest.json").read_text())
    snapshot = Path(manifest["bindings"][task["instance_id"]]["snapshot"])
    allowed_probes = (
        new_check_paths(snapshot, ledger) if config.version == "teacher_factory_v6" else set()
    )
    if config.version == "teacher_factory_v6" and record["allowed_probe_paths"] != sorted(
        allowed_probes
    ):
        raise ValueError("Generated check permissions differ from the pinned clean base")
    check_causal_replay(
        ObservedActions(
            steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
        ),
        ledger,
        (long_dir / "patch.diff").read_text(),
        alignment,
        allowed_probes=allowed_probes,
        require_localization=config.navigation_policy == "search_first",
        strict_writes=config.guarded_file_tools,
        guarded_source_edits=config.guarded_source_edits,
    )
    plan, proposal = compile_evidence_selection(
        (short_dir / "plan.txt").read_text(),
        ledger,
        {t["function"]["name"] for t in solve["tools"]},
        config.student,
        alignment,
        preserve_reads=config.version in {"teacher_factory_v5", "teacher_factory_v6"},
        require_localization=config.navigation_policy == "search_first",
        retention=config.compression_retention,
        selection=config.compression_selection,
    )
    replay = [json.loads(line) for line in (short_dir / "tools.jsonl").read_text().splitlines()]
    if config.rationale_mode == "prefix_only":
        from gemma4_agent.trajectories.prefix_generation import audit_rationales

        if (
            plan.model_dump() != json.loads((short_dir / "selected-plan.json").read_text())
            or proposal.model_dump()
            != json.loads((short_dir / "selected-evidence-plan.json").read_text())
            or digest(short_dir / "rationale-generation/result.json")
            != record["rationale_generation_sha256"]
        ):
            raise ValueError("Prefix annotation selector or provider provenance changed")
        plan = audit_rationales(
            short_dir / "rationale-generation",
            task["problem_statement"],
            replay,
            plan,
            (root / "policy/compression/rationale.md").read_text(),
        )
        proposal = proposal.model_copy(update={"steps": plan.steps, "final": plan.final})
    if config.rationale_mode == "actions_only":
        from gemma4_agent.trajectories.evidence_compression import action_targets

        if (
            plan.model_dump() != json.loads((short_dir / "selected-plan.json").read_text())
            or proposal.model_dump()
            != json.loads((short_dir / "selected-evidence-plan.json").read_text())
            or record.get("annotation_policy") != "actions_only_no_reconstructed_reasoning"
            or record.get("acceptance_policy") != "automated_v6_no_manual_selection"
        ):
            raise ValueError("Actions-only selection or automatic acceptance policy changed")
        plan = action_targets(plan)
        proposal = proposal.model_copy(update={"steps": plan.steps, "final": plan.final})
    if proposal.model_dump() != json.loads(
        (short_dir / "evidence-plan.json").read_text()
    ) or plan.model_dump() != json.loads((short_dir / "plan.json").read_text()):
        raise ValueError("Compression preservation map changed")
    from gemma4_agent.trajectories.sandbox import check_replay_tool_error

    expected_errors = expected_replay_errors(ledger, proposal)
    command_failures = (
        expected_command_failures(ledger, proposal) if config.compression_command_errors else {}
    )
    for index, execution in enumerate(replay):
        check_replay_tool_error(
            execution["result"],
            expected_errors.get(index),
            expected_command_failure=command_failures.get(index),
        )
    check_causal_replay(
        plan,
        replay,
        (short_dir / "patch.diff").read_text(),
        alignment,
        allowed_probes=allowed_probes,
        require_localization=config.navigation_policy == "search_first",
        strict_writes=config.guarded_file_tools,
        guarded_source_edits=config.guarded_source_edits,
    )
    expected_review = semantic_review_request(
        task["problem_statement"],
        alignment,
        ledger,
        record["messages"],
        proposal,
        (root / "policy/compression/review.md").read_text(),
        require_evidence=config.review_requirement_evidence,
        index_observations=config.review_observation_line_index,
        exact_quotes=config.review_quote_encoding == "schema_enum",
        issue_authority=config.review_issue_authority,
    )
    if config.review_binding_attempts > 1:
        from gemma4_agent.trajectories.review_binding import audit_binding_review

        verdict = audit_binding_review(
            config,
            short_dir / "semantic-review",
            expected_review,
            alignment,
            plan,
            record["messages"],
            task["problem_statement"],
        )
    else:
        if expected_review != json.loads(
            (short_dir / "semantic-review/effective_request.json").read_text()
        ):
            raise ValueError("Semantic review omitted or changed original/replayed evidence")
        verdict = (
            EvidenceTraceVerdict if config.review_requirement_evidence else TraceVerdict
        ).model_validate_json((short_dir / "semantic-review/result.json").read_text())
        if (
            verdict.model_dump()
            != (EvidenceTraceVerdict if config.review_requirement_evidence else TraceVerdict)
            .model_validate_json((short_dir / "semantic-review/answer.txt").read_text())
            .model_dump()
        ):
            raise ValueError("Semantic verdict differs from provider answer")
        require_semantic_acceptance(verdict)
        if config.review_requirement_evidence:
            if not isinstance(verdict, EvidenceTraceVerdict):
                raise ValueError("Audited requirement proof has the wrong schema")
            require_semantic_evidence(
                verdict,
                alignment,
                plan,
                record["messages"],
                task["problem_statement"],
                normalize_quote_typography=config.review_quote_typography_normalization,
                normalize_quote_layout=config.review_quote_layout_normalization,
                observation_line_index=config.review_observation_line_index,
                exact_requirement_quote=config.review_quote_encoding == "schema_enum",
                issue_authority=config.review_issue_authority,
            )
    if config.version == "teacher_factory_v6":
        second_stage = short_dir / "semantic-review-second"
        if digest(second_stage / "result.json") != record["semantic_review_second_sha256"]:
            raise ValueError("Independent automatic verdict changed")
        expected_second = semantic_review_request(
            task["problem_statement"],
            alignment,
            ledger,
            record["messages"],
            proposal,
            (root / "policy/compression/review.md").read_text()
            + "\nIndependent critical pass: inspect actual command arguments, false assertions, fabricated recovery, outside-workspace access, dropped caller/default context and omission dependencies. Do not require explanatory prose or judge-generated public checks. Accept only an educational, genuinely executed action sequence.",
            require_evidence=config.review_requirement_evidence,
            index_observations=config.review_observation_line_index,
            exact_quotes=config.review_quote_encoding == "schema_enum",
            issue_authority=config.review_issue_authority,
        )
        if config.review_binding_attempts > 1:
            from gemma4_agent.trajectories.review_binding import audit_binding_review

            second = audit_binding_review(
                config,
                second_stage,
                expected_second,
                alignment,
                plan,
                record["messages"],
                task["problem_statement"],
            )
        else:
            if expected_second != json.loads((second_stage / "effective_request.json").read_text()):
                raise ValueError("Independent automatic reviewer input changed")
            check_provider_lineage(
                second_stage, json.loads((second_stage / "usage.json").read_text())
            )
            second = (
                EvidenceTraceVerdict if config.review_requirement_evidence else TraceVerdict
            ).model_validate_json((second_stage / "answer.txt").read_text())
            if second.model_dump() != json.loads((second_stage / "result.json").read_text()):
                raise ValueError("Second automatic verdict differs from provider answer")
            require_semantic_acceptance(second)
            if config.review_requirement_evidence:
                if not isinstance(second, EvidenceTraceVerdict):
                    raise ValueError("Audited second requirement proof has the wrong schema")
                require_semantic_evidence(
                    second,
                    alignment,
                    plan,
                    record["messages"],
                    task["problem_statement"],
                    normalize_quote_typography=config.review_quote_typography_normalization,
                    normalize_quote_layout=config.review_quote_layout_normalization,
                    observation_line_index=config.review_observation_line_index,
                    exact_requirement_quote=config.review_quote_encoding == "schema_enum",
                    issue_authority=config.review_issue_authority,
                )
    prefixes = json.loads((short_dir / "prefix-review/result.json").read_text())
    if len(prefixes) != (
        0 if config.rationale_mode == "actions_only" else len(plan.steps) + bool(plan.final)
    ):
        raise ValueError("Missing pre-action causal verdicts")
    for index, row in enumerate(prefixes):
        stage = short_dir / f"prefix-review/step-{index}"
        check_provider_lineage(stage, json.loads((stage / "usage.json").read_text()))
        expected = prefix_review_request(
            task["problem_statement"],
            replay,
            plan,
            index,
            (root / "policy/compression/causal.md").read_text(),
        )
        if expected != json.loads((stage / "effective_request.json").read_text()):
            raise ValueError("Pre-action reviewer saw altered evidence or future observations")
        prefix = PrefixVerdict.model_validate_json((stage / "answer.txt").read_text())
        if prefix.model_dump() != row:
            raise ValueError("Pre-action verdict differs from original answer")
        require_prefix_acceptance(prefix)
    if any("<private_reference>" in json.dumps(m) for m in record["messages"]):
        raise ValueError("Private teacher attachment entered student messages")
