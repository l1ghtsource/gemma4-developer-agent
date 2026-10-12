import json
import re
import shlex
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NoReturn

from pydantic import Field
from unidiff import PatchSet

from gemma4_agent.trajectories.alignment import (
    AlignmentDecision,
    check_observation,
    is_public_check_command,
    public_check_command,
)
from gemma4_agent.trajectories.compression import parse_plan
from gemma4_agent.trajectories.contracts import (
    CompactAction,
    CompactPlan,
    ObservedActions,
    StrictRecord,
    StudentLimits,
)
from gemma4_agent.trajectories.guided import PRIVILEGED_TEXT, check_guided_grounding
from gemma4_agent.trajectories.paths import workspace_path
from gemma4_agent.trajectories.shell_probes import probe_dependencies, shell_setup_observed
from gemma4_agent.trajectories.source_views import shell_source_excerpt

PRIVILEGED_RATIONALE = re.compile(
    r"mirroring the production change|as (?:given|provided)|reference implementation|gold", re.I
)


class OmittedAction(StrictRecord):
    source_index: int = Field(ge=0)
    category: Literal["duplicate", "unrelated_detour", "superseded_edit", "failed_detour"]
    reason: str = Field(min_length=12)


class RequirementCoverage(StrictRecord):
    identifier: str
    step_indices: list[int] = Field(min_length=1)
    explanation: str = Field(min_length=12)


class EvidencePlan(StrictRecord):
    steps: list[CompactAction] = Field(min_length=1)
    final: str = Field(default="", max_length=2000)
    source_steps: list[list[int]]
    omissions: list[OmittedAction]
    requirement_coverage: list[RequirementCoverage]


class RetainedAction(StrictRecord):
    source_index: int = Field(ge=0)
    analysis: str = Field(max_length=2000)


class SelectedCoverage(StrictRecord):
    identifier: str
    source_indices: list[int] = Field(min_length=1)
    explanation: str = Field(min_length=12)


class EvidenceSelection(StrictRecord):
    retained_actions: list[RetainedAction] = Field(min_length=1)
    omissions: list[OmittedAction]
    requirement_coverage: list[SelectedCoverage]
    final: str = Field(default="", max_length=2000)


class OmissionSelection(StrictRecord):
    omissions: list[OmittedAction]
    requirement_coverage: list[SelectedCoverage]
    final: str = Field(default="", max_length=0)


class TraceVerdict(StrictRecord):
    decision: Literal["accept", "reject"]
    evidence_grounded: bool
    preserves_requirements: bool
    no_privileged_hindsight: bool
    checks_meaningful: bool
    problems: list[str]


class RequirementEvidence(StrictRecord):
    identifier: str
    issue_quote: str = Field(min_length=3)
    final_check_step: int = Field(ge=0)
    command_excerpt: str = Field(min_length=3, max_length=500)
    observed_excerpt: str = Field(min_length=3, max_length=500)
    reported_wrong_output: str = Field(max_length=250)
    interpretation: str = Field(min_length=20, max_length=1000)
    satisfied: bool


class EvidenceTraceVerdict(TraceVerdict):
    requirement_evidence: list[RequirementEvidence] = Field(min_length=1)


class PrefixVerdict(StrictRecord):
    decision: Literal["accept", "reject"]
    uses_only_available_evidence: bool
    no_future_observation_claims: bool
    problems: list[str]


def prefix_review_request(
    issue: str,
    ledger: list[dict[str, Any]],
    plan: CompactPlan,
    index: int,
    policy: str,
) -> list[dict[str, str]]:
    """Review a pre-action rationale without revealing its result or any future action."""
    payload = {
        "original_issue": issue,
        "prior_executed_actions_and_observations": ledger[:index],
        "pending_action": plan.steps[index].model_dump()
        if index < len(plan.steps)
        else {"kind": "final_summary", "content": plan.final},
        "output_schema": PrefixVerdict.model_json_schema(),
        "timing": "The pending action has NOT been executed. Its observation is unavailable."
        if index < len(plan.steps)
        else "All supplied actions have completed. Summarize only their observations; omitted original and private native-verification results are unavailable.",
    }
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def require_prefix_acceptance(verdict: PrefixVerdict) -> None:
    if (
        verdict.decision != "accept"
        or not verdict.uses_only_available_evidence
        or not verdict.no_future_observation_claims
        or verdict.problems
    ):
        raise ValueError("Causal-prefix review rejected rationale: " + "; ".join(verdict.problems))


def localization_succeeded(row: dict[str, Any]) -> bool:
    """Recognize an executed search command, excluding quoted names and failed searches."""
    if row["tool"] != "run_command":
        return False
    result = row["result"]
    if (
        result.get("status") != "ok"
        or result.get("exit_code", 0) != 0
        or result.get("stderr", "").strip()
        or not result.get("stdout", "").strip()
    ):
        return False
    try:
        lexer = shlex.shlex(
            row["arguments"].get("command", ""), posix=True, punctuation_chars=";&|"
        )
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return False
    beginning = True
    for index, token in enumerate(tokens):
        if token and set(token) <= set(";&|"):
            beginning = True
        elif beginning:
            if token in {"grep", "rg", "find"} or (
                token == "git" and tokens[index + 1 : index + 2] == ["grep"]
            ):
                return True
            beginning = False
    return False


def evidence_request(
    issue: str,
    rollout: dict[str, Any],
    tools: list[dict[str, Any]],
    limits: StudentLimits,
    alignment: AlignmentDecision,
    policy: str,
    error: str,
    *,
    preserve_reads: bool = False,
    allowed_probes: set[str] | None = None,
    require_localization: bool = True,
    retention: Literal["all_distinct", "causal"] = "all_distinct",
    selection: Literal["retained", "omissions"] = "retained",
) -> list[dict[str, str]]:
    # Private teacher reasoning can mention the answer. It is not a student rationale source.
    payload = {
        "original_issue": issue,
        "requirements": [r.model_dump() for r in alignment.requirements],
        "public_check_command": public_check_command(alignment.check_script)
        if alignment.check_script
        else None,
        "successful_rollout": {
            "executed_tools": [
                {"source_index": index, **row}
                for index, row in enumerate(rollout["executed_tools"])
            ],
            "final_production_patch": rollout["final_production_patch"],
        },
        "allowed_tools": tools,
        "allowed_new_check_files": sorted(allowed_probes or set()),
        "student_limits": limits.model_dump(),
        "previous_public_executor_or_budget_error": error,
        "output_schema": (
            OmissionSelection if selection == "omissions" else EvidenceSelection
        ).model_json_schema(),
        "full_evidence_required": True,
        "essential_source_indices": sorted(
            compression_lower_bound(
                rollout["executed_tools"],
                alignment,
                preserve_reads=preserve_reads,
                require_localization=require_localization,
                retention=retention,
            )
        ),
        "terminal_source_index": len(rollout["executed_tools"]) - 1,
        "essential_action_rule": "Retain EVERY listed original index unchanged, even if its file is not edited. Investigation and checks are part of the demonstration, not dispensable decoration.",
        "source_edit_dependencies": [
            {
                "source_index": index,
                "filepath": row["arguments"].get("filepath"),
                "candidate_prior_read_indices": [
                    prior
                    for prior, read in enumerate(rollout["executed_tools"][:index])
                    if observed_source_path(read)
                    == workspace_path(row["arguments"].get("filepath"))
                ],
            }
            for index, row in enumerate(rollout["executed_tools"])
            if row["tool"] in {"edit_file", "write_file"}
        ],
    }
    payload["navigation_policy"] = "search_first" if require_localization else "source_grounded"
    if preserve_reads:
        payload["read_retention_rule"] = (
            "Retain every first distinct successful file observation, including caller, "
            "test, documentation and settings context displayed by read_file or shell readers. "
            "Only later byte-identical reads of "
            "the same path and displayed range may be omitted as duplicates. A passing "
            "after-only check does not replace observed source or documentation context."
        )
    if selection == "omissions":
        payload["selection_encoding"] = "omissions_only"
        payload["selection_rule"] = (
            "Only list optional original indices to omit. The compiler retains every other index in original order and supplies empty reasoning. Never enumerate retained_actions. Cover each issue requirement with retained original indices."
        )
    if retention == "causal":
        payload["read_retention_rule"] = (
            "Mandatory reads ground every original successful production edit. Other original "
            "reads are optional only when irrelevant or redundant: preserve actual caller, "
            "API, default and fallback evidence needed by retained edits/checks. Meaningful "
            "failed behavior checks and public denials remain, with their actual recovery. "
            "Do not hide failures or remove setup/script/production-state dependencies."
        )
        payload["action_cost_hints"] = [
            {
                "source_index": i,
                "argument_characters": len(json.dumps(row["arguments"], ensure_ascii=False)),
                "observation_characters": len(json.dumps(row["result"], ensure_ascii=False)),
                "required": i in payload["essential_source_indices"],
            }
            for i, row in enumerate(rollout["executed_tools"])
        ]
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def observed_source_path(row: dict[str, Any]) -> str | None:
    """Bind successful file observations to their literal workspace source path."""
    if row["tool"] == "read_file" and row["result"].get("status") == "ok":
        return workspace_path(row["arguments"].get("filepath"))
    excerpt = shell_source_excerpt(row)
    return excerpt.path if excerpt else None


def new_check_paths(snapshot: Path, ledger: list[dict[str, Any]]) -> set[str]:
    """Permit temporary Python checks and new tests, never existing tests or symlink aliases."""
    with tarfile.open(snapshot) as archive:
        members = {str(PurePosixPath(m.name)): m for m in archive.getmembers()}
    allowed = set()
    for row in ledger:
        if row["tool"] not in {"write_file", "edit_file"}:
            continue
        raw = row["arguments"].get("filepath")
        if not isinstance(raw, str):
            continue
        path = PurePosixPath(raw.removeprefix("/workspace/"))
        if ".." in path.parts or ".git" in path.parts or path.suffix != ".py":
            continue
        if path.is_absolute():
            if path.parts[:2] == ("/", "tmp"):
                allowed.add(raw)
            continue
        if (
            str(path) not in members
            and (path.name.startswith("test_") or path.name.endswith("_test.py"))
            and not any(
                (member := members.get(str(parent))) and (member.issym() or member.islnk())
                for parent in path.parents
            )
        ):
            allowed.add(raw)
    return allowed


def observed_check_indices(ledger: list[dict[str, Any]]) -> set[int]:
    """Recognize checks against code actually written earlier, never a future script."""
    return set(probe_dependencies(ledger)) | {
        index for index, row in enumerate(ledger) if behavior_check_observed(row)
    }


def check_probe_grounding(ledger: list[dict[str, Any]], allowed: set[str]) -> None:
    """Require literal creation and visible source before changing a generated check."""
    visible: dict[str, str] = {}
    for row in ledger:
        path = row["arguments"].get("filepath")
        if not isinstance(path, str) or path not in allowed:
            continue
        path = path.removeprefix("/workspace/")
        args, result = row["arguments"], row["result"]
        if row["tool"] == "edit_file":
            old = args.get("old_string")
            if not isinstance(old, str) or not old or old not in visible.get(path, ""):
                raise ValueError("Generated check edit lacks previously observed source")
        if result.get("status") != "ok":
            continue
        if row["tool"] == "write_file":
            visible[path] = args["content"]
        elif row["tool"] == "edit_file":
            visible[path] = visible[path].replace(args["old_string"], args["new_string"])
        elif row["tool"] == "read_file":
            visible[path] = visible.get(path, "") + "\n" + result.get("content", "")


def essential_source_indices(
    ledger: list[dict[str, Any]],
    alignment: AlignmentDecision,
    *,
    preserve_reads: bool = False,
    require_localization: bool = True,
    retention: Literal["all_distinct", "causal"] = "all_distinct",
) -> set[int]:
    checks = [
        index
        for index, row in enumerate(ledger)
        if row["tool"] == "run_command"
        and alignment.check_script
        and is_public_check_command(row["arguments"].get("command", ""), alignment.check_script)
    ]
    first_search = next((i for i, row in enumerate(ledger) if localization_succeeded(row)), None)
    if (alignment.check_script and len(checks) < 2) or (
        require_localization and first_search is None
    ):
        raise ValueError("Original needs a successful search and original before/final checks")
    essential = {first_search} if first_search is not None else set()
    if checks:
        essential.update([checks[0], checks[-1]])
    if not alignment.check_script:
        # These are solver-visible checks, not invented judge scripts or withheld tests.
        essential.update(observed_check_indices(ledger))
    for index, dependencies in probe_dependencies(ledger).items():
        if index in essential:
            essential.update(dependencies)
    # Temporary state can be shared by later CLI checks. Preserve its actual setup,
    # even when an earlier shell wrapper masked the initial failure's exit status.
    essential.update(i for i, row in enumerate(ledger) if shell_setup_observed(row))
    if preserve_reads and retention == "all_distinct":
        seen = set()
        for index, row in enumerate(ledger):
            key = successful_read_key(row)
            if key is not None and key not in seen:
                essential.add(index)
                seen.add(key)
    if retention == "causal":
        essential.update(required_edit_reads(ledger))
    for index in checks[1:-1]:
        result = ledger[index]["result"]
        try:
            passed = (
                all(
                    check_observation(
                        result["stdout"], {r.identifier for r in alignment.requirements}
                    ).values()
                )
                and result.get("exit_code", 0) == 0
                and result.get("status") == "ok"
            )
        except (KeyError, ValueError):
            passed = False
        if not passed:
            essential.add(index)
    test_results = [(i, behavioral_test_failed(row)) for i, row in enumerate(ledger)]
    failed_tests = [i for i, failed in test_results if failed is True]
    if failed_tests and retention == "all_distinct":
        last_test = max(i for i, failed in test_results if failed is not None)
        # Preserve actual investigation/rechecks, not only the eventual green summary.
        essential.update(range(failed_tests[0], last_test + 1))
    original_errors = [
        i
        for i, row in enumerate(ledger)
        if row["result"].get("status") == "error" or command_failure_observed(row)
    ]
    if original_errors and retention == "all_distinct":
        essential.update(range(original_errors[0], len(ledger)))
    if retention == "causal":
        # A failed behavior check and its script/production dependencies remain real.
        # Unrelated command mistakes do not force every later read into the trace.
        essential.update(failed_tests)
        essential.update(
            i
            for i in original_errors
            if i in observed_check_indices(ledger)
            or ledger[i].get("origin") in {"public_file_write_guard", "public_source_edit_guard"}
        )
    return essential


def required_edit_reads(ledger: list[dict[str, Any]]) -> set[int]:
    """Retain all actual successful writes and minimal real read support for their anchors."""
    from gemma4_agent.trajectories.tool_guards import edit_anchor_observed

    required = set()
    for index, row in enumerate(ledger):
        if row["tool"] not in {"edit_file", "write_file"} or row["result"].get("status") != "ok":
            continue
        required.add(index)
        path = workspace_path(row["arguments"].get("filepath"))
        candidates = [
            i
            for i, r in enumerate(ledger[:index])
            if r["tool"] == "read_file"
            and r["result"].get("status") == "ok"
            and workspace_path(r["arguments"].get("filepath")) == path
        ]
        if row["tool"] == "write_file":
            # Whole-file writes retain all preceding views; never infer complete coverage.
            required.update(candidates)
            continue
        context = [
            i for i, r in enumerate(ledger[:index]) if r["tool"] in {"edit_file", "write_file"}
        ]
        if not edit_anchor_observed(
            row["arguments"], [ledger[i] for i in sorted(candidates + context)]
        ):
            raise ValueError("Original successful edit lacks direct observed anchor support")
        for candidate in candidates.copy():
            trial = [i for i in candidates if i != candidate]
            if edit_anchor_observed(row["arguments"], [ledger[i] for i in sorted(trial + context)]):
                candidates = trial
        required.update(candidates)
    return required


def compression_lower_bound(
    ledger: list[dict[str, Any]],
    alignment: AlignmentDecision,
    *,
    preserve_reads: bool,
    require_localization: bool,
    retention: Literal["all_distinct", "causal"] = "all_distinct",
) -> list[int]:
    """Prove an impossible action fit before spending model calls; never drop required evidence."""
    required = essential_source_indices(
        ledger,
        alignment,
        preserve_reads=preserve_reads,
        require_localization=require_localization,
        retention=retention,
    )
    if not ledger or ledger[-1]["tool"] != "submit_patch":
        raise ValueError("Original successful execution must end with submit_patch")
    required.add(len(ledger) - 1)
    return sorted(required)


def required_command_overruns(
    ledger: list[dict[str, Any]], required: list[int], command_seconds: int
) -> list[dict[str, Any]]:
    """Identify mandatory original commands already observed exceeding the student watchdog."""
    return [
        {"source_index": index, "wall_s": row["wall_s"], "command": row["arguments"]["command"]}
        for index in required
        if (row := ledger[index])["tool"] == "run_command"
        and isinstance(row.get("wall_s"), (int, float))
        and row["wall_s"] > command_seconds
    ]


def command_failure_observed(row: dict[str, Any]) -> bool:
    """Retain observed command errors, including masked Python/Git diagnostics."""
    if row["tool"] != "run_command":
        return False
    result = row["result"]
    output = result.get("stdout", "") + "\n" + result.get("stderr", "")
    return (
        result.get("exit_code", 0) != 0
        or bool(re.search(r"^\s*Traceback \(most recent call last\):\s*$", output, re.M))
        or bool(re.search(r"^fatal:\s", result.get("stderr", ""), re.M))
    )


def successful_read_key(row: dict[str, Any]) -> tuple[Any, ...] | None:
    """Conservatively retain actual file excerpts, including common shell read routes."""
    result = row["result"]
    if result.get("status") != "ok" or result.get("exit_code", 0) != 0:
        return None
    if row["tool"] == "read_file":
        return (
            row["tool"],
            workspace_path(row["arguments"]["filepath"]),
            result.get("start_line"),
            result.get("end_line"),
            result.get("content"),
        )
    if row["tool"] != "run_command" or not result.get("stdout", "").strip():
        return None
    command = row["arguments"]["command"]
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token and set(token) <= set(";&|<>"):
            segments.append([])
        else:
            segments[-1].append(token)
    for segment in segments:
        if not segment or not (
            segment[0] in {"cat", "sed", "awk", "head", "tail", "grep", "rg"}
            or segment[:2] in [["git", "grep"], ["git", "show"]]
        ):
            continue
        for token in segment[1:]:
            candidate = token.removeprefix("/workspace/")
            if candidate.startswith(("-", "/", "../")):
                continue
            if re.search(r"(?:\.(?:py|md|rst|toml|yaml|yml|ini|cfg|json)|README)$", candidate):
                return row["tool"], command, result["stdout"], result.get("stderr", "")
    return None


def expected_replay_errors(ledger: list[dict[str, Any]], proposal: EvidencePlan) -> dict[int, str]:
    """Bind recoverable tool failures to selected unmodified original actions."""
    expected = {}
    for index, sources in enumerate(proposal.source_steps):
        if len(sources) != 1:
            raise ValueError("Recovery requires one exact original action per replay step")
        result = ledger[sources[0]]["result"]
        if result.get("status") == "error":
            error = result.get("error_type")
            if not isinstance(error, str) or not error or "timeout" in error.lower():
                raise ValueError("Original failure lacks a replayable non-timeout error identity")
            expected[index] = error
    return expected


def expected_command_failures(
    ledger: list[dict[str, Any]], proposal: EvidencePlan
) -> dict[int, bool]:
    """Compare replay failures with their real original single-action provenance."""
    failures = {}
    for index, sources in enumerate(proposal.source_steps):
        if len(sources) != 1:
            raise ValueError("Command failure checks require one exact original action")
        original = ledger[sources[0]]
        if original["tool"] == "run_command":
            failures[index] = command_failure_observed(original)
    return failures


def shell_invocations(command: str) -> list[list[str]]:
    """Recognize simple shell invocations through explicit env and timeout wrappers."""
    try:
        lexer = shlex.shlex(command, punctuation_chars=";&|", posix=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return []
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token and set(token) <= set(";&|"):
            segments.append([])
        else:
            segments[-1].append(token)
    invocations = []
    for segment in segments:
        while segment and re.fullmatch(r"[A-Za-z_]\w*=.*", segment[0], re.S):
            segment = segment[1:]
        if segment and segment[0] == "env":
            segment = segment[1:]
            if segment[:1] == ["--"]:
                segment = segment[1:]
            while segment and re.fullmatch(r"[A-Za-z_]\w*=.*", segment[0], re.S):
                segment = segment[1:]
        if segment and segment[0] == "timeout":
            segment = segment[1:]
            if segment[:1] == ["--"]:
                segment = segment[1:]
            if not segment or not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", segment[0]):
                continue
            segment = segment[1:]
        if segment:
            invocations.append(segment)
    return invocations


def behavioral_test_failed(row: dict[str, Any]) -> bool | None:
    """Recognize standard executed test runners and failures hidden by shell pipelines."""
    if row["tool"] != "run_command":
        return None
    test = any(
        segment[0] == "pytest"
        or (
            segment[0] in {"python", "python3"}
            and segment[1:3] in [["-m", "pytest"], ["-m", "unittest"]]
        )
        for segment in shell_invocations(row["arguments"].get("command", ""))
    )
    if not test:
        return None
    result = row["result"]
    output = result.get("stdout", "") + "\n" + result.get("stderr", "")
    return (
        result.get("exit_code", 0) != 0
        or result.get("status") != "ok"
        or bool(
            re.search(r"\b[1-9]\d* (?:failed|errors?)\b|^FAILED\b|^ERROR\b|FAILED \(", output, re.M)
        )
    )


def behavior_check_observed(row: dict[str, Any], scripts: dict[str, str] | None = None) -> bool:
    """Recognize a visible runner or inline Python assertions; semantics remain reviewed."""
    if behavioral_test_failed(row) is not None:
        return True
    if row["tool"] != "run_command":
        return False
    command = row["arguments"].get("command", "")
    invocations = shell_invocations(command)
    import ast

    bodies = []
    for segment in invocations:
        if segment[0] in {"python", "python3"} and segment[1:2] == ["-c"] and len(segment) > 2:
            bodies.append(segment[2])
        elif segment[0] in {"python", "python3"} and len(segment) > 1 and scripts:
            path = segment[1].removeprefix("/workspace/")
            if path in scripts:
                bodies.append(scripts[path])
    stdin_python = any(
        segment[0] in {"python", "python3"} and segment[1:2] == ["-"] for segment in invocations
    )
    for match in re.finditer(
        r"\bpython(?:3)?\s+-\s+<<-?\s*(['\"]?)(\w+)\1\s*\n(.*?)\n\s*\2(?:\n|$)",
        command,
        re.S,
    ):
        if stdin_python:
            bodies.append(match.group(3))
    for script in bodies:
        try:
            tree = ast.parse(script)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.Assert) for node in ast.walk(tree)):
            return True
    return False


def action_targets(plan: CompactPlan) -> CompactPlan:
    """Exclude reconstructed prose from targets, preserving every actual tool argument."""
    return CompactPlan(
        steps=[step.model_copy(update={"analysis": ""}) for step in plan.steps], final=""
    )


def compile_evidence_selection(
    text: str,
    ledger: list[dict[str, Any]],
    tools: set[str],
    limits: StudentLimits,
    alignment: AlignmentDecision,
    *,
    preserve_reads: bool = False,
    require_localization: bool = True,
    retention: Literal["all_distinct", "causal"] = "all_distinct",
    selection: Literal["retained", "omissions"] = "retained",
) -> tuple[CompactPlan, EvidencePlan]:
    """Select real teacher actions; the model cannot rewrite tool arguments or lineage."""
    if selection == "omissions":
        omitted = OmissionSelection.model_validate_json(text)
        omitted_indices = {row.source_index for row in omitted.omissions}
        selected = EvidenceSelection(
            retained_actions=[
                RetainedAction(source_index=i, analysis="")
                for i in range(len(ledger))
                if i not in omitted_indices
            ],
            omissions=omitted.omissions,
            requirement_coverage=omitted.requirement_coverage,
            final=omitted.final,
        )
    else:
        selected = EvidenceSelection.model_validate_json(text)
    indices = [row.source_index for row in selected.retained_actions]
    if indices != sorted(set(indices)) or any(index >= len(ledger) for index in indices):
        raise ValueError("Selected original actions must be unique, in range and in causal order")
    positions = {index: position for position, index in enumerate(indices)}
    if any(
        source not in positions
        for coverage in selected.requirement_coverage
        for source in coverage.source_indices
    ):
        raise ValueError("Every coverage source_index must refer to an actually retained action")
    proposal = EvidencePlan(
        steps=[
            CompactAction(
                tool_name=ledger[row.source_index]["tool"],
                arguments=ledger[row.source_index]["arguments"],
                analysis=row.analysis,
            )
            for row in selected.retained_actions
        ],
        source_steps=[[index] for index in indices],
        omissions=selected.omissions,
        requirement_coverage=[
            RequirementCoverage(
                identifier=coverage.identifier,
                step_indices=[positions[index] for index in coverage.source_indices],
                explanation=coverage.explanation,
            )
            for coverage in selected.requirement_coverage
        ],
        final=selected.final,
    )
    return parse_evidence_plan(
        proposal.model_dump_json(),
        ledger,
        tools,
        limits,
        alignment,
        preserve_reads=preserve_reads,
        require_localization=require_localization,
        retention=retention,
    )


def parse_evidence_plan(
    text: str,
    ledger: list[dict[str, Any]],
    tools: set[str],
    limits: StudentLimits,
    alignment: AlignmentDecision,
    *,
    preserve_reads: bool = False,
    require_localization: bool = True,
    retention: Literal["all_distinct", "causal"] = "all_distinct",
) -> tuple[CompactPlan, EvidencePlan]:
    proposal = EvidencePlan.model_validate_json(text)
    plan = parse_plan(
        json.dumps({"steps": [s.model_dump() for s in proposal.steps], "final": proposal.final}),
        tools,
        limits,
    )
    if len(proposal.source_steps) != len(plan.steps) or any(
        not indices for indices in proposal.source_steps
    ):
        raise ValueError("Every compact action needs original executed-action lineage")
    retained = [index for indices in proposal.source_steps for index in indices]
    omitted = [row.source_index for row in proposal.omissions]
    if (
        len(set(retained)) != len(retained)
        or len(set(omitted)) != len(omitted)
        or set(retained) & set(omitted)
        or set(retained + omitted) != set(range(len(ledger)))
    ):
        raise ValueError(
            "Every original action must be retained exactly once or explicitly classified as omitted"
        )
    protected = essential_source_indices(
        ledger,
        alignment,
        preserve_reads=preserve_reads,
        require_localization=require_localization,
        retention=retention,
    )
    if not protected <= set(retained):
        raise ValueError(
            "Compression removed essential original source indices: "
            + str(sorted(protected - set(retained)))
            + "; required: "
            + str(sorted(protected))
        )
    for step, indices in zip(plan.steps, proposal.source_steps, strict=True):
        if any(ledger[index]["tool"] != step.tool_name for index in indices):
            raise ValueError("Compact action lineage refers to a different tool mechanism")
        if any(index in protected for index in indices) and (
            len(indices) != 1 or step.arguments != ledger[indices[0]]["arguments"]
        ):
            raise ValueError("Keep essential localization and public behavior commands unchanged")
    expected = {r.identifier for r in alignment.requirements}
    if {r.identifier for r in proposal.requirement_coverage} != expected or len(
        proposal.requirement_coverage
    ) != len(expected):
        raise ValueError("Compression omitted an original issue requirement")
    for row in proposal.requirement_coverage:
        if any(not 0 <= index < len(plan.steps) for index in row.step_indices):
            raise ValueError("Requirement coverage refers to a nonexistent step")
    if (
        any(
            PRIVILEGED_TEXT.search(s.analysis) or PRIVILEGED_RATIONALE.search(s.analysis)
            for s in plan.steps
        )
        or PRIVILEGED_TEXT.search(plan.final)
        or PRIVILEGED_RATIONALE.search(plan.final)
    ):
        raise ValueError("Compressed student explanation mentions private answer knowledge")
    return plan, proposal


def check_causal_replay(
    plan: CompactPlan | ObservedActions,
    ledger: list[dict[str, Any]],
    patch: str,
    alignment: AlignmentDecision,
    *,
    allowed_probes: set[str] | None = None,
    require_localization: bool = True,
    strict_writes: bool = False,
    guarded_source_edits: bool = False,
) -> None:
    """Require observed source, exact edits and actual checks under the declared navigation policy."""
    if len(plan.steps) != len(ledger):
        raise ValueError("Replay is missing actions")
    if guarded_source_edits and not strict_writes:
        raise ValueError("Source edit guards require the public file-write contract")
    changed = {f.path for f in PatchSet(patch)}
    probe_paths = {workspace_path(path) for path in allowed_probes or set()}
    sources = []
    localized = False
    editing = []
    check_indices = []
    checks = []
    if strict_writes:
        from gemma4_agent.trajectories.tool_guards import check_guard_ledger

        check_guard_ledger(ledger, guarded_source_edits=guarded_source_edits)
    for i, (step, execution) in enumerate(zip(plan.steps, ledger, strict=True)):
        if step.tool_name != execution["tool"] or step.arguments != execution["arguments"]:
            raise ValueError("Causal plan differs from executed actions")
        if (
            step.tool_name == "read_file"
            and workspace_path(step.arguments.get("filepath")) in changed
            and not localized
            and require_localization
        ):
            raise ValueError("Production diagnosis must follow actual repository localization")
        if step.tool_name == "run_command":
            command = step.arguments.get("command", "")
            if localization_succeeded(execution):
                localized = True
            if alignment.check_script and is_public_check_command(command, alignment.check_script):
                result = execution["result"]
                if result.get("status") != "ok" or result.get("exit_code", 0) != 0:
                    raise ValueError("Public check must execute successfully in both states")
                checks.append(
                    check_observation(
                        result["stdout"], {r.identifier for r in alignment.requirements}
                    )
                )
                check_indices.append(i)
        elif step.tool_name in {"edit_file", "write_file"}:
            if strict_writes and execution["result"].get("error_type") == "FileWriteProtected":
                # A real public denial changes no file. Preserve it and its recovery.
                continue
            if (
                guarded_source_edits
                and execution["result"].get("error_type") == "SourceNotObserved"
            ):
                # An audited actual source denial is a recoverable observation, not an edit.
                continue
            if (isinstance(plan, CompactPlan) or strict_writes) and workspace_path(
                step.arguments.get("filepath")
            ) not in changed | probe_paths:
                raise ValueError(
                    "Student replay may edit only final production paths, not tests or scratch files"
                )
            if require_localization and not localized:
                raise ValueError("An edit was not preceded by actual repository localization")
            cosmetic_document = step.arguments.get("filepath", "").endswith((".md", ".rst"))
            if workspace_path(step.arguments.get("filepath")) not in probe_paths and (
                alignment.check_script or not cosmetic_document
            ):
                editing.append(i)
        if (
            step.tool_name in {"read_file", "edit_file", "write_file"}
            and workspace_path(step.arguments.get("filepath")) in changed
        ) or (step.tool_name == "run_command" and observed_source_path(execution) in changed):
            sources.append((step, execution))
    if not editing:
        raise ValueError("No actual source edit in demonstration")
    if alignment.check_script and (
        len(checks) < 2
        or not check_indices[0] < min(editing)
        or not check_indices[-1] > max(editing)
    ):
        raise ValueError("Keep the same behavior check before and after all source changes")
    if alignment.check_script and (all(checks[0].values()) or not all(checks[-1].values())):
        raise ValueError("Replay did not demonstrate original issue FAIL-to-PASS")
    observed_checks = observed_check_indices(ledger)
    if not alignment.check_script and not any(
        index > max(editing)
        and index in observed_checks
        and row["result"].get("status") == "ok"
        and row["result"].get("exit_code", 0) == 0
        and behavioral_test_failed(row) is not True
        and not command_failure_observed(row)
        for index, row in enumerate(ledger)
    ):
        raise ValueError("Keep an actually executed successful behavior check after the final edit")
    check_probe_grounding(ledger, allowed_probes or set())
    # Reuse literal visibility validation without forbidding supporting caller/source reads.
    check_guided_grounding(
        ObservedActions(steps=[s for s, _ in sources]), [r for _, r in sources], patch
    )


def semantic_review_request(
    issue: str,
    alignment: AlignmentDecision,
    original_ledger: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    proposal: EvidencePlan,
    policy: str,
    *,
    require_evidence: bool = False,
    index_observations: bool = False,
    exact_quotes: bool = False,
    issue_authority: bool = False,
) -> list[dict[str, str]]:
    payload: dict[str, Any] = {
        "original_issue": issue,
        "requirements": [r.model_dump() for r in alignment.requirements],
        "original_executed_ledger": original_ledger,
        "executed_student_messages": messages,
        "preservation_map": proposal.model_dump(),
        "output_schema": (
            EvidenceTraceVerdict if require_evidence else TraceVerdict
        ).model_json_schema(),
    }
    if require_evidence:
        payload["requirement_evidence_contract"] = (
            "For each issue requirement, copy an exact issue quote, cite one actual final "
            "post-edit run_command step and ONE contiguous byte-exact command/stdout or "
            "stderr substring each; never join text or use ellipses. State the "
            "wrong output reported by the issue if any, otherwise use an empty string. "
            "If the final observed result reproduces a reported wrong output for the "
            "same input, mark satisfied=false and reject. A broad suite summary alone "
            "does not prove an untested requirement."
        )
    if index_observations:
        if not require_evidence:
            raise ValueError("Indexed observations require per-requirement evidence")
        observed = [row for row in messages if row.get("role") == "tool"]
        if len(observed) != len(proposal.steps):
            raise ValueError("Indexed review requires every replay observation")
        catalog = []
        for index, (step, row) in enumerate(zip(proposal.steps, observed, strict=True)):
            if step.tool_name != "run_command":
                continue
            result = json.loads(row["content"])
            catalog.append(
                {
                    "final_check_step": index,
                    "observed_lines": visible_result_lines(result),
                }
            )
        payload["actual_replay_check_lines"] = catalog
        payload["requirement_evidence_contract"] = (
            "For every requirement use its exact identifier and an actual post-edit "
            "run_command final_check_step. Set command_excerpt to step_index:N "
            "with N equal to final_check_step; the controller binds the real command. "
            "In observed_excerpt return only "
            "line_index:N, where N is a listed actual line_index for that step. "
            "The controller obtains the line bytes from the real tool result; never "
            "copy or approximate timing, counts or output text. Issue quotes may use "
            "curly/straight quotation marks but must otherwise match the original. "
            "A line saying tests passed is not enough when assertions encode the "
            "reported wrong behavior. Report exact wrong outputs from the issue; "
            "reject if the post-edit output still includes that wrong result."
        )
    if issue_authority:
        if not require_evidence:
            raise ValueError("Issue-authoritative review requires per-requirement evidence")
        payload["original_issue_is_authoritative"] = True
        payload["requirement_evidence_contract"] = (
            "The complete original issue controls the task. Automatically derived "
            "requirement identifiers and meanings are advisory hypotheses, not ground "
            "truth. Interpret each exact quote in the full issue and observed public "
            "source; never invent a type restriction or treat every reproduced output "
            "as wrong. It may be a working contrast. For each identifier explain the "
            "actually supported expectation in interpretation, then bind a real final "
            "post-edit check and its actual observation. Report a literal wrong output "
            "only when the original issue identifies it as wrong for this same input; "
            "otherwise leave reported_wrong_output empty. Another input may correctly "
            "produce the same value. Choose the line for the relevant input, not an "
            "unrelated result or generic success marker. Inspect the actual assertions "
            "and reject an uncorrected bug even when the script asserts its wrong value. "
            "No original issue condition may be removed; no inferred condition may be "
            "added. Command/line indices bind provenance, not semantic satisfaction."
        )
    if exact_quotes:
        if not require_evidence:
            raise ValueError("Exact requirement quotes require per-requirement evidence")
        payload["requirement_evidence_contract"] += (
            " The output schema fixes each identifier and its complete original "
            "issue_quote as a pair. Select that pair exactly; do not shorten, reflow, "
            "paraphrase or add headings. Citation encoding does not establish "
            "satisfaction: still inspect the actual assertions and observed behavior."
        )
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def require_semantic_acceptance(verdict: TraceVerdict) -> None:
    if (
        verdict.decision != "accept"
        or verdict.problems
        or not all(
            (
                verdict.evidence_grounded,
                verdict.preserves_requirements,
                verdict.no_privileged_hindsight,
                verdict.checks_meaningful,
            )
        )
    ):
        raise ValueError("Semantic SFT review rejected replay: " + "; ".join(verdict.problems))


def visible_result_lines(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Offer bounded verbatim output lines with stable original indices."""
    lines = (str(result.get("stdout", "")) + "\n" + str(result.get("stderr", ""))).splitlines()
    visible = [i for i, line in enumerate(lines) if line.strip()]
    if len(visible) > 80:
        visible = visible[:40] + visible[-40:]
    return [{"line_index": i, "text": lines[i]} for i in visible]


class ReviewBindingError(ValueError):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def require_semantic_evidence(
    verdict: EvidenceTraceVerdict,
    alignment: AlignmentDecision,
    plan: CompactPlan,
    messages: list[dict[str, Any]],
    issue: str,
    *,
    normalize_quote_typography: bool = False,
    normalize_quote_layout: bool = False,
    observation_line_index: bool = False,
    exact_requirement_quote: bool = False,
    distinguish_binding_errors: bool = False,
    issue_authority: bool = False,
) -> None:
    """Bind each claimed requirement check to an executed post-edit observation."""
    require_semantic_acceptance(verdict)

    def binding_error(kind: str, message: str) -> NoReturn:
        if distinguish_binding_errors:
            raise ReviewBindingError(kind, message)
        raise ValueError(message)

    expected = {row.identifier: row for row in alignment.requirements}
    observed = [row for row in messages if row.get("role") == "tool"]
    if len(observed) != len(plan.steps):
        raise ValueError("Semantic requirement proof lacks the complete replay")
    proofs = verdict.requirement_evidence
    if len(proofs) != len(expected) or {row.identifier for row in proofs} != set(expected):
        binding_error(
            "requirement_identity",
            "Semantic requirement proof omits or duplicates an issue requirement",
        )
    results = [json.loads(row["content"]) for row in observed]
    last_edit = max(
        (
            i
            for i, step in enumerate(plan.steps)
            if step.tool_name in {"edit_file", "write_file"} and results[i].get("status") == "ok"
        ),
        default=-1,
    )
    for proof in proofs:
        requirement = expected[proof.identifier]
        quote = proof.issue_quote
        original = requirement.quote
        if normalize_quote_typography or normalize_quote_layout:
            typography = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
            quote = quote.translate(typography)
            original = original.translate(typography)
        if normalize_quote_layout:
            quote = " ".join(quote.split())
            original = " ".join(original.split())
        quote_bound = quote == original if exact_requirement_quote else quote in original
        if not proof.satisfied:
            raise ValueError("Semantic requirement proof contradicts the original issue")
        if not quote_bound:
            binding_error(
                "issue_quote", "Semantic requirement proof contradicts the original issue"
            )
        if proof.reported_wrong_output and proof.reported_wrong_output not in issue:
            binding_error(
                "reported_wrong_output",
                "Semantic requirement proof invents a reported wrong output",
            )
        if (
            not issue_authority
            and not proof.reported_wrong_output
            and "produces" in requirement.quote.lower()
            and re.search(
                r"\bshould not match\b|\bwrong\b|\bincorrect\b", requirement.meaning, re.I
            )
        ):
            binding_error(
                "reported_wrong_output",
                "Semantic requirement proof omits an issue-reported wrong output",
            )
        index = proof.final_check_step
        if index <= last_edit or index >= len(plan.steps):
            binding_error(
                "check_index", "Semantic requirement proof does not cite a final post-edit check"
            )
        step = plan.steps[index]
        command_bound = (
            proof.command_excerpt == f"step_index:{index}"
            if observation_line_index
            else proof.command_excerpt in step.arguments.get("command", "")
        )
        if step.tool_name != "run_command" or not command_bound:
            binding_error(
                "command_citation", "Semantic requirement proof cites an unexecuted check command"
            )
        result = results[index]
        if result.get("status") != "ok" or result.get("exit_code", 0) != 0:
            binding_error("check_index", "Semantic requirement proof cites a failed final check")
        output = str(result.get("stdout", "")) + "\n" + str(result.get("stderr", ""))
        observed_excerpt = proof.observed_excerpt
        if observation_line_index:
            selected = re.fullmatch(r"line_index:([0-9]+)", observed_excerpt)
            candidates = {row["line_index"]: row["text"] for row in visible_result_lines(result)}
            if selected is None or int(selected.group(1)) not in candidates:
                binding_error(
                    "observation_citation",
                    "Semantic requirement proof selects an unavailable output line",
                )
            observed_excerpt = candidates[int(selected.group(1))]
        elif observed_excerpt not in output:
            binding_error(
                "observation_citation", "Semantic requirement proof invents a check observation"
            )
        wrong_value_remains = (
            proof.reported_wrong_output.strip() == observed_excerpt.strip()
            if issue_authority
            else proof.reported_wrong_output
            in (output if observation_line_index else observed_excerpt)
        )
        if proof.reported_wrong_output and wrong_value_remains:
            raise ValueError("Final check still shows an issue-reported wrong output")
