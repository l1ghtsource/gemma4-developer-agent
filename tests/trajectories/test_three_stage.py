import asyncio
import json
import subprocess
import sys
from copy import deepcopy
from types import ModuleType
from typing import Any

import pytest

from gemma4_agent.trajectories.agent import literal_teaching_instruction
from gemma4_agent.trajectories.alignment import (
    AlignmentDecision,
    check_differential,
    check_observation,
    is_public_check_command,
    public_check_command,
    validate_alignment,
)
from gemma4_agent.trajectories.contracts import CompactAction, CompactPlan, StudentLimits
from gemma4_agent.trajectories.evidence_compression import (
    EvidenceTraceVerdict,
    PrefixVerdict,
    TraceVerdict,
    behavioral_test_failed,
    check_causal_replay,
    command_failure_observed,
    compile_evidence_selection,
    essential_source_indices,
    evidence_request,
    localization_succeeded,
    parse_evidence_plan,
    prefix_review_request,
    require_prefix_acceptance,
    require_semantic_acceptance,
    require_semantic_evidence,
    semantic_review_request,
)
from gemma4_agent.trajectories.sandbox import NativeSandbox

PATCH = "diff --git a/core.py b/core.py\n--- a/core.py\n+++ b/core.py\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.fixture
def alignment() -> AlignmentDecision:
    return AlignmentDecision(
        decision="accept",
        reason="Issue explicitly requests new behavior",
        requirements=[
            {
                "identifier": "fix",
                "quote": "return new",
                "meaning": "Correct public return value",
                "patch_paths": ["core.py"],
            }
        ],
        unrelated_changes=[],
        check_script='import json\nprint(json.dumps({"fix": True}))',
    )


@pytest.fixture
def ledger(alignment: AlignmentDecision) -> list[dict[str, Any]]:
    rows = [
        (
            "run_command",
            {"command": "git grep -n old"},
            {"status": "ok", "stdout": "core.py:1:old"},
        ),
        (
            "read_file",
            {"filepath": "core.py"},
            {
                "status": "ok",
                "content": "old",
                "start_line": 1,
                "end_line": 1,
                "total_lines": 1,
                "is_truncated": False,
            },
        ),
        (
            "run_command",
            {"command": public_check_command(alignment.check_script)},
            {"status": "ok", "stdout": '{"fix":false}', "exit_code": 0},
        ),
        (
            "edit_file",
            {"filepath": "core.py", "old_string": "old", "new_string": "new"},
            {"status": "ok"},
        ),
        (
            "run_command",
            {"command": public_check_command(alignment.check_script)},
            {"status": "ok", "stdout": '{"fix":true}', "exit_code": 0},
        ),
        ("submit_patch", {}, {"status": "ok"}),
    ]
    return [{"tool": name, "arguments": args, "result": result} for name, args, result in rows]


def proposal(ledger: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "steps": [
            {
                "tool_name": r["tool"],
                "arguments": r["arguments"],
                "analysis": "Inspect observed source before the next action",
            }
            for r in ledger
        ],
        "final": "Implemented the requested behavior.",
        "source_steps": [[i] for i in range(len(ledger))],
        "omissions": [],
        "requirement_coverage": [
            {
                "identifier": "fix",
                "step_indices": [1, 2, 3, 4],
                "explanation": "Visible source and unchanged public check establish the fix",
            }
        ],
    }


def selection_coverage(ledger: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "identifier": row["identifier"],
            "source_indices": row["step_indices"],
            "explanation": row["explanation"],
        }
        for row in proposal(ledger)["requirement_coverage"]
    ]


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_pipeline_hidden_python_error_preserves_recovery(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, stream: str
) -> None:
    ledger.insert(
        1,
        {
            "tool": "run_command",
            "arguments": {
                "command": "python -c 'import package; print(package.__version__)' | head"
            },
            "result": {
                "status": "ok",
                "exit_code": 0,
                stream: "Traceback (most recent call last):\n"
                '  File "<string>", line 1, in <module>\n'
                "AttributeError: module 'package' has no attribute '__version__'\n",
            },
        },
    )
    assert command_failure_observed(ledger[1])
    assert essential_source_indices(ledger, alignment) == set(range(len(ledger)))


@pytest.mark.parametrize(
    ("tool", "output"),
    [
        ("read_file", "Traceback (most recent call last):\nAttributeError: example\n"),
        ("run_command", 'core.py:10:print("Traceback (most recent call last):")\n'),
        ("run_command", "3 passed in0.2s\n"),
    ],
)
def test_source_text_and_green_summary_are_not_command_tracebacks(tool: str, output: str) -> None:
    assert not command_failure_observed(
        {"tool": tool, "arguments": {}, "result": {"status": "ok", "stdout": output}}
    )


@pytest.mark.parametrize(
    "result",
    [
        {"status": "ok", "exit_code": 0, "stderr": "fatal: unable to resolve revision: -A\n"},
        {"status": "ok", "exit_code": 1, "stdout": "", "stderr": ""},
    ],
)
def test_git_pipeline_failure_and_nonzero_status_preserve_recovery(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, result: dict[str, Any]
) -> None:
    ledger.insert(
        1,
        {
            "tool": "run_command",
            "arguments": {"command": "git grep -n symbol -A 30 -- src/ | head -45"},
            "result": result,
        },
    )
    assert command_failure_observed(ledger[1])
    assert essential_source_indices(ledger, alignment) == set(range(len(ledger)))


def test_alignment_rejects_patch_invented_requirement(alignment: AlignmentDecision) -> None:
    with pytest.raises(ValueError, match="contiguous verbatim"):
        validate_alignment(alignment, "a different issue", PATCH)


def test_alignment_retry_identifies_invalid_path(alignment: AlignmentDecision) -> None:
    alignment.requirements[0].patch_paths = ["imagined.py"]
    with pytest.raises(ValueError, match=r"imagined\.py.*allowed paths.*core\.py"):
        validate_alignment(alignment, "return new", PATCH)


def test_private_teaching_is_not_a_state_template(monkeypatch: pytest.MonkeyPatch) -> None:
    private = "Reference f'{placeholders}' and {'R1': True}; literal {problem_description}."
    context = object()
    calls: list[tuple[str, Any]] = []

    async def inject(template: str, readonly_context: Any) -> str:
        calls.append((template, readonly_context))
        return template.replace("{problem_description}", "Issue with {missing_state}")

    module = ModuleType("google.adk.utils.instructions_utils")
    monkeypatch.setattr(module, "inject_session_state", inject, raising=False)
    monkeypatch.setitem(sys.modules, "google.adk.utils.instructions_utils", module)

    async def resolve() -> str:
        return await literal_teaching_instruction("Solve {problem_description}", private)(context)

    resolved = asyncio.run(resolve())
    assert resolved == "Solve Issue with {missing_state}\n\n" + private
    assert calls == [("Solve {problem_description}", context)]


@pytest.mark.parametrize(
    "script", ['open("/tmp/production.diff")', "import subprocess", "import pathlib", 'eval("1")']
)
def test_alignment_check_cannot_introspect_answer(
    alignment: AlignmentDecision, script: str
) -> None:
    alignment.check_script = script
    with pytest.raises(ValueError, match=r"introspection|private|behavior APIs"):
        validate_alignment(alignment, "return new", PATCH)


def test_alignment_proves_real_transition_not_setup_failure(alignment: AlignmentDecision) -> None:
    versions = {
        v: {"exit_code": 0, "timed_out": False, "stdout": json.dumps({"fix": v == "patched"})}
        for v in ["base", "patched"]
    }
    check_differential(versions, alignment.requirements)
    versions["base"]["exit_code"] = 1
    with pytest.raises(ValueError, match="setup failure"):
        check_differential(versions, alignment.requirements)


@pytest.mark.parametrize(
    "handler", ["except:", "except Exception:", "except (KeyError, BaseException):"]
)
def test_judge_cannot_hide_a_broken_reproducer(alignment: AlignmentDecision, handler: str) -> None:
    alignment.check_script = "try:\n    bad_api()\n" + handler + "\n    pass\n"
    with pytest.raises(ValueError, match="broad exception"):
        validate_alignment(alignment, "return new", PATCH)


def test_judge_can_catch_a_specific_reported_error(alignment: AlignmentDecision) -> None:
    alignment.check_script = "try:\n    missing_attribute()\nexcept KeyError:\n    pass\n"
    validate_alignment(alignment, "return new", PATCH)


def test_public_check_allows_only_exact_script_and_actual_workspace(
    alignment: AlignmentDecision,
) -> None:
    canonical = public_check_command(alignment.check_script)
    assert is_public_check_command(canonical, alignment.check_script)
    assert is_public_check_command(
        canonical.removeprefix("cd /workspace && "), alignment.check_script
    )
    for command in [canonical + " || true", canonical.replace("/workspace", "/tmp"), "true"]:
        assert not is_public_check_command(command, alignment.check_script)


@pytest.mark.parametrize("stdout", ["PASS", '{"fix":1}', '{"fix":true,"extra":true}'])
def test_print_and_integer_success_do_not_qualify(stdout: str) -> None:
    with pytest.raises(ValueError, match=r"Expecting|Boolean"):
        check_observation(stdout, {"fix"})


def test_compression_retains_search_cause_and_differential(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    plan, _ = parse_evidence_plan(
        json.dumps(proposal(ledger)),
        ledger,
        {r["tool"] for r in ledger},
        StudentLimits(),
        alignment,
    )
    check_causal_replay(plan, ledger, PATCH, alignment)


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("shell_read", [False, True])
def test_conservative_selection_retains_supporting_reads_not_only_changed_source(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, duplicate: bool, shell_read: bool
) -> None:
    if shell_read:
        ledger[1] = {
            "tool": "run_command",
            "arguments": {"command": "cd /workspace && sed -n '1,50p' core.py"},
            "result": {"status": "ok", "exit_code": 0, "stdout": "Original production source."},
        }
    read = deepcopy(ledger[1])
    if not duplicate:
        if shell_read:
            read["arguments"]["command"] = "cd /workspace && cat docs/api.md | head -60"
            read["result"]["stdout"] = "The API page renders source docstrings."
        else:
            read["arguments"]["filepath"] = "docs/api.md"
            read["result"]["content"] = "The API page renders source docstrings."
    original = [*ledger[:2], read, *ledger[2:]]
    selection = {
        "retained_actions": [
            {"source_index": i, "analysis": "Inspect or update the observed source."}
            for i in range(len(original))
            if i != 2
        ],
        "omissions": [
            {
                "source_index": 2,
                "category": "duplicate" if duplicate else "unrelated_detour",
                "reason": "Later checks supposedly replace the observed documentation context.",
            }
        ],
        "requirement_coverage": [
            {
                "identifier": "fix",
                "source_indices": [1, 3, 4, 5],
                "explanation": "Source and unchanged checks support the fix.",
            }
        ],
        "final": "Implemented the requested behavior.",
    }
    args = (
        json.dumps(selection),
        original,
        {r["tool"] for r in original},
        StudentLimits(),
        alignment,
    )
    compile_evidence_selection(*args)
    if duplicate:
        compile_evidence_selection(*args, preserve_reads=True)
    else:
        with pytest.raises(ValueError, match="essential original source indices"):
            compile_evidence_selection(*args, preserve_reads=True)


@pytest.mark.parametrize("removed", [0, 2, 4])
def test_compression_cannot_drop_essential_steps(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, removed: int
) -> None:
    data = proposal(ledger)
    data["source_steps"][removed] = []
    with pytest.raises(ValueError, match="lineage"):
        parse_evidence_plan(
            json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
        )


def test_protected_lineage_cannot_be_assigned_to_fake_check(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    data = proposal(ledger)
    data["steps"][2]["arguments"] = {"command": "true"}
    with pytest.raises(ValueError, match="unchanged"):
        parse_evidence_plan(
            json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
        )


def test_replay_rejects_readless_known_patch(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger.pop(1)
    plan = CompactPlan(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
    )
    with pytest.raises(ValueError, match="Read the complete"):
        check_causal_replay(plan, ledger, PATCH, alignment)


def test_replay_rejects_invented_success(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger[4]["result"]["stdout"] = '{"fix":false}'
    plan = CompactPlan(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
    )
    with pytest.raises(ValueError, match="FAIL-to-PASS"):
        check_causal_replay(plan, ledger, PATCH, alignment)


def test_replay_preserves_real_intermediate_failure(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    intermediate = deepcopy(ledger[2])
    ledger.insert(4, intermediate)
    plan = CompactPlan(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
    )
    check_causal_replay(plan, ledger, PATCH, alignment)
    data = proposal(ledger)
    data["source_steps"][4] = []
    with pytest.raises(ValueError, match="lineage"):
        parse_evidence_plan(
            json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
        )


def test_check_before_last_edit_cannot_certify_final_patch(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger.insert(5, deepcopy(ledger[3]))
    plan = CompactPlan(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
    )
    with pytest.raises(ValueError, match="after all source changes"):
        check_causal_replay(plan, ledger, PATCH, alignment)


def test_private_reasoning_never_enters_compressor(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    request = evidence_request(
        "return new",
        {
            "executed_tools": ledger,
            "final_production_patch": PATCH,
            "reasoning_by_call": [{"reasoning": "SECRET"}],
        },
        [],
        StudentLimits(),
        alignment,
        "policy",
        "",
    )
    assert "SECRET" not in json.dumps(request)
    indexed = json.loads(request[1]["content"])["successful_rollout"]["executed_tools"]
    assert indexed == [{"source_index": index, **row} for index, row in enumerate(ledger)]
    assert json.loads(request[1]["content"])["essential_source_indices"] == [0, 2, 4, 5]
    assert json.loads(request[1]["content"])["terminal_source_index"] == 5
    assert json.loads(request[1]["content"])["source_edit_dependencies"] == [
        {"source_index": 3, "filepath": "core.py", "candidate_prior_read_indices": [1]}
    ]


@pytest.mark.parametrize(
    ("command", "stderr", "expected"),
    [
        ("cd /workspace && git grep -n old", "", True),
        ("ls && grep -n old core.py | head", "", True),
        ('echo "grep old"', "", False),
        ("python -c \"print('grep old')\"", "", False),
        ("git grep -n old | head", "fatal: failed to create thread", False),
    ],
)
def test_localization_requires_actual_successful_search(
    ledger: list[dict[str, Any]], command: str, stderr: str, expected: bool
) -> None:
    row = deepcopy(ledger[0])
    row["arguments"]["command"] = command
    row["result"]["stderr"] = stderr
    assert localization_succeeded(row) is expected


def test_semantic_acceptance_needs_all_gates() -> None:
    verdict = TraceVerdict(
        decision="accept",
        evidence_grounded=True,
        preserves_requirements=True,
        no_privileged_hindsight=True,
        checks_meaningful=True,
        problems=[],
    )
    require_semantic_acceptance(verdict)
    broken = deepcopy(verdict)
    broken.evidence_grounded = False
    with pytest.raises(ValueError, match="rejected"):
        require_semantic_acceptance(broken)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("wrong_output", "still shows"),
        ("invented_output", "invents"),
        ("old_check", "post-edit"),
        ("missing_requirement", "omits or duplicates"),
    ],
)
def test_per_requirement_review_proof_binds_to_real_final_check(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, change: str, error: str
) -> None:
    plan = CompactPlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in ledger]
    )
    messages = [{"role": "tool", "content": json.dumps(row["result"])} for row in ledger]
    proof = {
        "identifier": "fix",
        "issue_quote": "return new",
        "final_check_step": 4,
        "command_excerpt": "json.dumps",
        "observed_excerpt": '{"fix":true}',
        "reported_wrong_output": "",
        "interpretation": "The final actual public check reports the requested new behavior.",
        "satisfied": True,
    }
    verdict = EvidenceTraceVerdict(
        decision="accept",
        evidence_grounded=True,
        preserves_requirements=True,
        no_privileged_hindsight=True,
        checks_meaningful=True,
        problems=[],
        requirement_evidence=[proof],
    )
    issue = "return new"
    require_semantic_evidence(verdict, alignment, plan, messages, issue)
    if change == "wrong_output":
        alignment.requirements[0].quote += '\nObserved wrong output: {"fix":true}'
        issue += '\nObserved wrong output: {"fix":true}'
        verdict.requirement_evidence[0].reported_wrong_output = "true"
    elif change == "invented_output":
        verdict.requirement_evidence[0].observed_excerpt = "invented result"
    elif change == "old_check":
        verdict.requirement_evidence[0].final_check_step = 2
        verdict.requirement_evidence[0].observed_excerpt = '{"fix":false}'
    else:
        verdict.requirement_evidence = []
    with pytest.raises(ValueError, match=error):
        require_semantic_evidence(verdict, alignment, plan, messages, issue)


def test_requirement_quote_normalization_changes_typography_only(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    alignment.requirements[0].quote = 'return "new"'
    plan = CompactPlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in ledger]
    )
    messages = [{"role": "tool", "content": json.dumps(row["result"])} for row in ledger]
    verdict = EvidenceTraceVerdict(
        decision="accept",
        evidence_grounded=True,
        preserves_requirements=True,
        no_privileged_hindsight=True,
        checks_meaningful=True,
        problems=[],
        requirement_evidence=[
            {
                "identifier": "fix",
                "issue_quote": "return \u201cnew\u201d",
                "final_check_step": 4,
                "command_excerpt": "json.dumps",
                "observed_excerpt": '{"fix":true}',
                "reported_wrong_output": "",
                "interpretation": "The executed check reports the required new behavior.",
                "satisfied": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="contradicts"):
        require_semantic_evidence(verdict, alignment, plan, messages, 'return "new"')
    require_semantic_evidence(
        verdict, alignment, plan, messages, 'return "new"', normalize_quote_typography=True
    )
    verdict.requirement_evidence[0].issue_quote = "return \u2018old\u2019"
    with pytest.raises(ValueError, match="contradicts"):
        require_semantic_evidence(
            verdict, alignment, plan, messages, 'return "new"', normalize_quote_typography=True
        )


def test_requirement_quote_layout_normalization_preserves_content(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    alignment.requirements[0].quote = "### Expected behavior\n\nReturn the new value.\n"
    plan = CompactPlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in ledger]
    )
    messages = [{"role": "tool", "content": json.dumps(row["result"])} for row in ledger]
    verdict = EvidenceTraceVerdict(
        decision="accept",
        evidence_grounded=True,
        preserves_requirements=True,
        no_privileged_hindsight=True,
        checks_meaningful=True,
        problems=[],
        requirement_evidence=[
            {
                "identifier": "fix",
                "issue_quote": "### Expected behavior Return the new value.",
                "final_check_step": 4,
                "command_excerpt": "json.dumps",
                "observed_excerpt": '{"fix":true}',
                "reported_wrong_output": "",
                "interpretation": "The executed check reports the requested new value.",
                "satisfied": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="contradicts"):
        require_semantic_evidence(
            verdict, alignment, plan, messages, alignment.requirements[0].quote
        )
    require_semantic_evidence(
        verdict,
        alignment,
        plan,
        messages,
        alignment.requirements[0].quote,
        normalize_quote_layout=True,
    )
    verdict.requirement_evidence[0].issue_quote = "### Expected behavior Return the old value."
    with pytest.raises(ValueError, match="contradicts"):
        require_semantic_evidence(
            verdict,
            alignment,
            plan,
            messages,
            alignment.requirements[0].quote,
            normalize_quote_layout=True,
        )


def test_exact_requirement_quote_rejects_shortened_citation(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    alignment.requirements[0].quote = "The API must return new and preserve the fallback."
    plan = CompactPlan(
        steps=[CompactAction(tool_name=row["tool"], arguments=row["arguments"]) for row in ledger]
    )
    messages = [{"role": "tool", "content": json.dumps(row["result"])} for row in ledger]
    verdict = EvidenceTraceVerdict(
        decision="accept",
        evidence_grounded=True,
        preserves_requirements=True,
        no_privileged_hindsight=True,
        checks_meaningful=True,
        problems=[],
        requirement_evidence=[
            {
                "identifier": "fix",
                "issue_quote": "return new",
                "final_check_step": 4,
                "command_excerpt": "json.dumps",
                "observed_excerpt": '{"fix":true}',
                "reported_wrong_output": "",
                "interpretation": "The actual public check returns the expected value.",
                "satisfied": True,
            }
        ],
    )
    require_semantic_evidence(verdict, alignment, plan, messages, alignment.requirements[0].quote)
    with pytest.raises(ValueError, match="contradicts"):
        require_semantic_evidence(
            verdict,
            alignment,
            plan,
            messages,
            alignment.requirements[0].quote,
            exact_requirement_quote=True,
        )
    verdict.requirement_evidence[0].issue_quote = alignment.requirements[0].quote
    require_semantic_evidence(
        verdict,
        alignment,
        plan,
        messages,
        alignment.requirements[0].quote,
        exact_requirement_quote=True,
    )


def test_indexed_requirement_observation_uses_actual_replay_line(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    from gemma4_agent.trajectories.evidence_compression import EvidencePlan

    plan = EvidencePlan.model_validate(proposal(ledger))
    compact = CompactPlan(steps=plan.steps, final=plan.final)
    messages = [{"role": "tool", "content": json.dumps(row["result"])} for row in ledger]
    request = semantic_review_request(
        "return new",
        alignment,
        ledger,
        messages,
        plan,
        "review policy",
        require_evidence=True,
        index_observations=True,
    )
    catalog = json.loads(request[1]["content"])["actual_replay_check_lines"]
    assert {row["final_check_step"] for row in catalog} == {0, 2, 4}
    assert catalog[-1]["observed_lines"] == [{"line_index": 0, "text": '{"fix":true}'}]
    with pytest.raises(ValueError, match="require per-requirement evidence"):
        semantic_review_request(
            "return new",
            alignment,
            ledger,
            messages,
            plan,
            "review policy",
            index_observations=True,
        )
    verdict = EvidenceTraceVerdict(
        decision="accept",
        evidence_grounded=True,
        preserves_requirements=True,
        no_privileged_hindsight=True,
        checks_meaningful=True,
        problems=[],
        requirement_evidence=[
            {
                "identifier": "fix",
                "issue_quote": "return new",
                "final_check_step": 4,
                "command_excerpt": "step_index:4",
                "observed_excerpt": "line_index:0",
                "reported_wrong_output": "",
                "interpretation": "The selected actual line reports the requested return value.",
                "satisfied": True,
            }
        ],
    )
    require_semantic_evidence(
        verdict, alignment, compact, messages, "return new", observation_line_index=True
    )
    verdict.requirement_evidence[0].observed_excerpt = "line_index:2"
    with pytest.raises(ValueError, match="unavailable"):
        require_semantic_evidence(
            verdict, alignment, compact, messages, "return new", observation_line_index=True
        )
    verdict.requirement_evidence[0].observed_excerpt = "line_index:0"
    messages[4]["content"] = json.dumps(
        {"status": "ok", "stdout": '{"fix":true}\nwrong', "exit_code": 0}
    )
    verdict.requirement_evidence[0].reported_wrong_output = "wrong"
    with pytest.raises(ValueError, match="still shows"):
        require_semantic_evidence(
            verdict,
            alignment,
            compact,
            messages,
            "return new; wrong",
            observation_line_index=True,
        )


def test_semantic_review_observes_every_original_action(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    from gemma4_agent.trajectories.evidence_compression import EvidencePlan

    plan = EvidencePlan.model_validate(proposal(ledger))
    messages = [{"role": "user", "content": "return new"}]
    request = semantic_review_request(
        "return new", alignment, ledger, messages, plan, "review policy"
    )
    payload = json.loads(request[1]["content"])
    assert payload["original_executed_ledger"] == ledger
    assert payload["executed_student_messages"] == messages
    assert payload["preservation_map"] == plan.model_dump()


def test_prefix_reviewer_cannot_see_pending_or_future_results(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    plan, _ = parse_evidence_plan(
        json.dumps(proposal(ledger)),
        ledger,
        {r["tool"] for r in ledger},
        StudentLimits(),
        alignment,
    )
    ledger[4]["result"]["stdout"] = "FUTURE_SECRET"
    request = prefix_review_request("return new", ledger, plan, 4, "prefix policy")
    payload = json.loads(request[1]["content"])
    assert payload["prior_executed_actions_and_observations"] == ledger[:4]
    assert payload["pending_action"] == plan.steps[4].model_dump()
    assert "FUTURE_SECRET" not in json.dumps(request)


def test_prefix_future_claim_rejection_is_binding() -> None:
    verdict = PrefixVerdict(
        decision="accept",
        uses_only_available_evidence=True,
        no_future_observation_claims=False,
        problems=[],
    )
    with pytest.raises(ValueError, match="Causal-prefix"):
        require_prefix_acceptance(verdict)


def test_final_summary_has_only_replay_evidence(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    plan, _ = parse_evidence_plan(
        json.dumps(proposal(ledger)),
        ledger,
        {r["tool"] for r in ledger},
        StudentLimits(),
        alignment,
    )
    request = prefix_review_request("return new", ledger, plan, len(plan.steps), "policy")
    payload = json.loads(request[1]["content"])
    assert payload["pending_action"] == {"kind": "final_summary", "content": plan.final}
    assert payload["prior_executed_actions_and_observations"] == ledger
    assert "private native-verification results are unavailable" in payload["timing"]


def test_selection_compiler_preserves_actual_actions_and_lineage(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    data: dict[str, Any] = {
        "retained_actions": [
            {"source_index": index, "analysis": "Inspect the next relevant behavior"}
            for index in range(len(ledger))
        ],
        "omissions": [],
        "requirement_coverage": selection_coverage(ledger),
        "final": "Implemented the behavior.",
    }
    plan, mapping = compile_evidence_selection(
        json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
    )
    assert mapping.source_steps == [[index] for index in range(len(ledger))]
    assert [(s.tool_name, s.arguments) for s in plan.steps] == [
        (row["tool"], row["arguments"]) for row in ledger
    ]
    invalid = json.loads(json.dumps(data))
    invalid["retained_actions"][0]["arguments"] = {"command": "invented"}
    with pytest.raises(ValueError, match="Extra inputs"):
        compile_evidence_selection(
            json.dumps(invalid), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
        )


def test_omissions_only_keeps_actual_actions_and_rejects_lost_edit_evidence(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger.insert(2, deepcopy(ledger[1]))
    coverage = [
        {
            "identifier": "fix",
            "source_indices": [2, 3, 4, 5],
            "explanation": "The retained source view, unchanged checks and edit establish the fix",
        }
    ]
    selection = {
        "omissions": [
            {
                "source_index": 1,
                "category": "duplicate",
                "reason": "The later identical source observation supports the same edit",
            }
        ],
        "requirement_coverage": coverage,
        "final": "",
    }
    plan, mapping = compile_evidence_selection(
        json.dumps(selection),
        ledger,
        {row["tool"] for row in ledger},
        StudentLimits(),
        alignment,
        preserve_reads=True,
        retention="causal",
        selection="omissions",
    )
    assert mapping.source_steps == [[0], [2], [3], [4], [5], [6]]
    assert [step.arguments for step in plan.steps] == [
        ledger[i]["arguments"] for i in [0, 2, 3, 4, 5, 6]
    ]
    selection["omissions"][0]["source_index"] = 2
    selection["requirement_coverage"][0]["source_indices"] = [1, 3, 4, 5]
    with pytest.raises(ValueError, match="essential original source indices"):
        compile_evidence_selection(
            json.dumps(selection),
            ledger,
            {row["tool"] for row in ledger},
            StudentLimits(),
            alignment,
            preserve_reads=True,
            retention="causal",
            selection="omissions",
        )


@pytest.mark.parametrize("indices", [[0, 2, 1, 3, 4, 5], [0, 1, 2, 3, 4, 4], [0, 1, 2, 3, 4, 90]])
def test_selection_cannot_reorder_duplicate_or_invent_actions(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, indices: list[int]
) -> None:
    data = {
        "retained_actions": [{"source_index": i, "analysis": "Inspect next"} for i in indices],
        "omissions": [],
        "requirement_coverage": selection_coverage(ledger),
    }
    with pytest.raises(ValueError, match="unique, in range and in causal order"):
        compile_evidence_selection(
            json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
        )


@pytest.mark.parametrize("middle_passed", [True, False])
def test_only_redundant_successful_middle_check_may_be_omitted(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision, middle_passed: bool
) -> None:
    duplicate = deepcopy(ledger[4])
    duplicate["result"]["stdout"] = json.dumps({"fix": middle_passed})
    ledger.insert(4, duplicate)
    data = {
        "retained_actions": [
            {"source_index": i, "analysis": "Check next"} for i in [0, 1, 2, 3, 5, 6]
        ],
        "omissions": [
            {
                "source_index": 4,
                "category": "duplicate",
                "reason": "The final identical check retains the successful verification",
            }
        ],
        "requirement_coverage": [
            {
                "identifier": "fix",
                "source_indices": [1, 2, 3, 5],
                "explanation": "Visible diagnosis and original before/final public checks retained",
            }
        ],
    }
    if middle_passed:
        plan, mapping = compile_evidence_selection(
            json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
        )
        assert mapping.requirement_coverage[0].step_indices == [1, 2, 3, 4]
        check_causal_replay(plan, [ledger[i] for i in [0, 1, 2, 3, 5, 6]], PATCH, alignment)
    else:
        with pytest.raises(ValueError, match="essential original source indices"):
            compile_evidence_selection(
                json.dumps(data), ledger, {r["tool"] for r in ledger}, StudentLimits(), alignment
            )


def test_failed_search_preserves_recovery_without_satisfying_localization(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    failed = deepcopy(ledger[0])
    failed["result"]["stderr"] = "fatal: grep failed to create thread"
    ledger.insert(0, failed)
    assert not localization_succeeded(ledger[0])
    assert localization_succeeded(ledger[1])
    assert essential_source_indices(ledger, alignment) == set(range(len(ledger)))


def test_replay_cannot_modify_a_test_omitted_by_patch_filter(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger[3]["arguments"]["filepath"] = "tests/test_core.py"
    plan = CompactPlan(
        steps=[CompactAction(tool_name=r["tool"], arguments=r["arguments"]) for r in ledger]
    )
    with pytest.raises(ValueError, match="final production paths"):
        check_causal_replay(plan, ledger, PATCH, alignment)


def test_native_search_threads_are_pinned_without_rewriting_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = NativeSandbox("unix:///tmp/fixture.sock", "fixture")
    calls: list[tuple[str, ...]] = []

    def fake_docker(*args: str, timeout: float = 900) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "match", "")

    monkeypatch.setattr(sandbox, "docker", fake_docker)
    command = "git grep -n example"
    assert sandbox.exec("fixture", command, timeout=3).exit_code == 0
    assert calls[0][-1] == command
    for value in ["GIT_CONFIG_COUNT=1", "GIT_CONFIG_KEY_0=grep.threads", "GIT_CONFIG_VALUE_0=1"]:
        assert value in calls[0]


@pytest.mark.parametrize(
    ("command", "stdout", "expected"),
    [
        ("python -m pytest tests/ -q | tail -4", "1 failed, 444 passed", True),
        ("pytest -q", "2 errors in 1s", True),
        ("cd /workspace && python -m unittest", "FAILED (failures=1)", True),
        ("python -m pytest -q", "445 passed", False),
        ("printf 'pytest'", "1 failed", None),
        ("git grep -n pytest", "1 failed", None),
    ],
)
def test_actual_test_failure_recognizes_piped_summaries(
    command: str, stdout: str, expected: bool | None
) -> None:
    row = {
        "tool": "run_command",
        "arguments": {"command": command},
        "result": {"status": "ok", "stdout": stdout, "stderr": "", "exit_code": 0},
    }
    assert behavioral_test_failed(row) is expected


def test_compression_preserves_failed_test_investigation_and_rechecks(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    extras = [
        {
            "tool": "run_command",
            "arguments": {"command": "python -m pytest -q | tail -4"},
            "result": {"status": "ok", "exit_code": 0, "stdout": "1 failed, 444 passed"},
        },
        {
            "tool": "read_file",
            "arguments": {"filepath": "tests/test_roundtrip.py"},
            "result": {"status": "ok", "content": "existing test source"},
        },
        {
            "tool": "run_command",
            "arguments": {"command": "python -m pytest -q"},
            "result": {"status": "ok", "exit_code": 0, "stdout": "445 passed"},
        },
    ]
    ledger[5:5] = extras
    assert essential_source_indices(ledger, alignment) == {0, 2, 4, 5, 6, 7}


@pytest.mark.parametrize("error_type", ["DifferentError", "TimeoutError"])
def test_replay_does_not_allow_unmatched_or_timed_out_errors(error_type: str) -> None:
    from gemma4_agent.trajectories.sandbox import check_replay_tool_error

    with pytest.raises(ValueError, match="Replay tool action failed"):
        check_replay_tool_error(
            {"status": "error", "error_type": error_type},
            "CommandError" if error_type == "DifferentError" else error_type,
        )


def test_replay_continues_real_original_failure_into_recovery() -> None:
    from gemma4_agent.trajectories.sandbox import execute_plan

    plan = CompactPlan(
        steps=[
            CompactAction(tool_name="check", arguments={}),
            CompactAction(tool_name="recover", arguments={}),
        ]
    )
    messages: list[dict[str, Any]] = []
    error = {"status": "error", "error_type": "CommandError", "error_message": "AssertionError"}
    observations, _ = execute_plan(
        plan.steps,
        {"check": lambda: error, "recover": lambda: {"status": "ok", "stdout": "fixed"}},
        messages,
        expected_errors={0: "CommandError"},
    )
    assert observations[0]["result"] == error
    assert observations[1]["result"]["stdout"] == "fixed"
    assert json.loads(messages[1]["content"]) == error


def test_original_tool_failure_and_recovery_cannot_be_omitted(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger.insert(
        3,
        {
            "tool": "run_command",
            "arguments": {"command": "python -c 'assert False'"},
            "result": {"status": "error", "error_type": "CommandError"},
        },
    )
    assert essential_source_indices(ledger, alignment) == {0, 2, 3, 4, 5, 6}
    from gemma4_agent.trajectories.evidence_compression import EvidencePlan, expected_replay_errors

    evidence = EvidencePlan.model_validate(proposal(ledger))
    assert expected_replay_errors(ledger, evidence) == {3: "CommandError"}


def test_failed_exact_edit_does_not_change_visible_source() -> None:
    from gemma4_agent.trajectories.guided import check_guided_grounding

    plan = CompactPlan(
        steps=[
            CompactAction(tool_name="read_file", arguments={"filepath": "core.py"}),
            CompactAction(
                tool_name="edit_file",
                arguments={"filepath": "core.py", "old_string": "old", "new_string": "wrong"},
            ),
            CompactAction(
                tool_name="edit_file",
                arguments={"filepath": "core.py", "old_string": "old", "new_string": "new"},
            ),
        ]
    )
    ledger = [
        {"result": {"status": "ok", "content": "old"}},
        {"result": {"status": "error", "error_type": "EditError"}},
        {"result": {"status": "ok"}},
    ]
    check_guided_grounding(plan, ledger, PATCH)


def test_production_read_before_localization_is_rejected(
    ledger: list[dict[str, Any]], alignment: AlignmentDecision
) -> None:
    ledger[0], ledger[1] = ledger[1], ledger[0]
    plan = CompactPlan(steps=proposal(ledger)["steps"])
    with pytest.raises(ValueError, match="diagnosis must follow actual repository localization"):
        check_causal_replay(plan, ledger, PATCH, alignment)
