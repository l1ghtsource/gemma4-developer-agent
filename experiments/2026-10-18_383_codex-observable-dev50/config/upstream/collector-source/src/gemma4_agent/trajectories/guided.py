import asyncio
import gzip
import hashlib
import json
import re
import shlex
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from unidiff import PatchSet

from gemma4_agent.trajectories.agent import context, initial_prompt, instrument_tools
from gemma4_agent.trajectories.budgets import check_limits, gemma_messages, training_encoding
from gemma4_agent.trajectories.compression import parse_plan
from gemma4_agent.trajectories.contracts import (
    CollectionConfig,
    CompactPlan,
    ObservedActions,
    digest,
    write_json,
)
from gemma4_agent.trajectories.paths import workspace_path
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.sandbox import NativeSandbox, execute_plan
from gemma4_agent.trajectories.source_views import merge_observed_lines, shell_source_excerpt
from gemma4_agent.trajectories.verifier import production_patch, verify

PRIVILEGED_TEXT = re.compile(
    r"reference patch|gold (?:patch|solution)|provided patch|supplied (?:patch|answer|solution)|"
    r"hidden tests?|teacher context|ground.truth",
    re.IGNORECASE,
)
UNOBSERVED_TEST_CLAIM = re.compile(
    r"tests? (?:have )?passed|all tests pass|test suite passes|verified by (?:the )?tests",
    re.IGNORECASE,
)
GUIDED_TOOLS = {"read_file", "edit_file", "write_file", "run_command", "submit_patch"}


def source_ranges(patch: str) -> list[dict[str, Any]]:
    """Read bounded actual base excerpts around every production hunk."""
    ranges = []
    for file in PatchSet(patch):
        if file.is_added_file:
            continue
        intervals = sorted(
            (max(1, hunk.source_start - 15), max(1, hunk.source_start + hunk.source_length + 15))
            for hunk in file
        )
        merged: list[tuple[int, int]] = []
        for start, end in intervals:
            if merged and start <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        for start, end in merged:
            for offset in range(start, end + 1, 120):
                ranges.append(
                    {
                        "filepath": file.path,
                        "start_line": offset,
                        "end_line": min(end, offset + 119),
                    }
                )
    return ranges


def validate_guided_plan(plan: CompactPlan, patch: str) -> None:
    """Require source grounding and forbid shell patch shortcuts in student actions."""
    files = {file.path: file for file in PatchSet(patch)}
    read = set()
    checks = 0
    for step in plan.steps:
        if PRIVILEGED_TEXT.search(step.analysis) or UNOBSERVED_TEST_CLAIM.search(step.analysis):
            raise ValueError("Student intention mentions privileged teacher material")
        if step.tool_name in {"read_file", "edit_file", "write_file"}:
            path = step.arguments.get("filepath")
            if path not in files:
                raise ValueError("Guided actions must use only supplied production paths")
            if step.tool_name == "read_file":
                read.add(path)
            elif not files[path].is_added_file and path not in read:
                raise ValueError("An existing source must be read before its edit or write")
        elif step.tool_name == "run_command":
            checks += 1
            if checks > 1 or step.arguments.get("command") != "git diff --check":
                raise ValueError("Only one optional git diff --check command is allowed")
        elif step.tool_name != "submit_patch":
            raise ValueError("Unsupported reference-guided action")
    if PRIVILEGED_TEXT.search(plan.final) or UNOBSERVED_TEST_CLAIM.search(plan.final):
        raise ValueError("Student final message mentions privileged teacher material")


def check_guided_grounding(
    plan: CompactPlan | ObservedActions, ledger: list[dict[str, Any]], patch: str
) -> None:
    """Edits must use source actually visible in preceding replay observations."""
    if len(plan.steps) != len(ledger):
        raise ValueError("Missing real guided execution records")
    files = {file.path: file for file in PatchSet(patch)}
    visible: dict[str, list[str]] = {}
    complete_reads = set()
    observed_lines: dict[str, dict[int, str]] = {}

    def observe(path: str, content: str, start: int | None) -> None:
        known = observed_lines.setdefault(path, {})
        if start is not None and any(
            index in known and known[index] != text
            for index, text in enumerate(content.splitlines(), start=start)
        ):
            visible[path] = []
            complete_reads.discard(path)
        fragments = visible.setdefault(path, [])
        fragments.append(content)
        if start is not None:
            fragments.extend(merge_observed_lines(known, content, start))

    for step, execution in zip(plan.steps, ledger, strict=True):
        if step.tool_name == "run_command":
            excerpt = shell_source_excerpt(
                {
                    "tool": step.tool_name,
                    "arguments": step.arguments,
                    "result": execution.get("result", {}),
                }
            )
            if excerpt is not None and excerpt.path in files:
                observe(excerpt.path, excerpt.content, excerpt.start_line)
            continue
        if step.tool_name not in {"read_file", "edit_file", "write_file"}:
            continue
        path = workspace_path(step.arguments.get("filepath"))
        if not isinstance(path, str):
            raise ValueError("Guided source actions require a literal workspace filepath")
        if step.tool_name == "read_file":
            value = execution["result"]
            if value.get("status", "ok") != "ok":
                continue
            content = value.get("content", "")
            observe(
                path,
                content,
                value.get("start_line") if isinstance(value.get("start_line"), int) else None,
            )
            if (
                value.get("start_line") == 1
                and not value.get("is_truncated", True)
                and value.get("total_lines") == len(content.splitlines())
            ):
                complete_reads.add(path)
        elif step.tool_name == "edit_file":
            old, new = step.arguments.get("old_string"), step.arguments.get("new_string")
            if not isinstance(old, str) or not old or not isinstance(new, str):
                raise ValueError("Guided edits need nonempty literal source replacements")
            if not any(
                old in text or (old.endswith("\n") and text.endswith(old[:-1]))
                for text in visible.get(path, [])
            ):
                raise ValueError("Read the complete old_string before editing " + str(path))
            if execution["result"].get("status") == "error":
                continue
            observed_lines.pop(path, None)
            visible[path] = [
                text.replace(old, new)
                if old in text
                else text[: -len(old[:-1])] + new.removesuffix("\n")
                if old.endswith("\n") and text.endswith(old[:-1])
                else text
                for text in visible[path]
            ]
        elif step.tool_name == "write_file":
            if not files[path].is_added_file and path not in complete_reads:
                raise ValueError(
                    "An existing whole-file write requires a complete untruncated read"
                )


def patch_text(hunk: Any, *, source: bool) -> str:
    """Preserve literal diff text including files without a trailing newline."""
    parts = []
    included_previous = False
    for line in hunk:
        if line.line_type == "\\":
            if included_previous:
                parts[-1] = parts[-1].removesuffix("\n")
            continue
        included_previous = line.is_context or (line.is_removed if source else line.is_added)
        if included_previous:
            parts.append(line.value)
    return "".join(parts)


def action_catalog(patch: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compile exact source reads and patch literals; GLM cannot corrupt edit strings."""
    actions: list[dict[str, Any]] = []
    for index, source in enumerate(sources):
        actions.append(
            {
                "action_id": f"read_{index}",
                "tool_name": "read_file",
                "arguments": source["arguments"],
            }
        )
    for file in PatchSet(patch):
        if file.is_removed_file or file.is_rename:
            raise ValueError("Reference catalog does not support removed or renamed files")
        if file.is_added_file:
            actions.append(
                {
                    "action_id": f"edit_{len(actions)}",
                    "tool_name": "write_file",
                    "arguments": {
                        "filepath": file.path,
                        "content": "".join(patch_text(h, source=False) for h in file),
                    },
                }
            )
        else:
            for hunk in file:
                actions.append(
                    {
                        "action_id": f"edit_{len(actions)}",
                        "tool_name": "edit_file",
                        "arguments": {
                            "filepath": file.path,
                            "old_string": patch_text(hunk, source=True),
                            "new_string": patch_text(hunk, source=False),
                        },
                    }
                )
    actions.extend(
        [
            {
                "action_id": "check",
                "tool_name": "run_command",
                "arguments": {"command": "git diff --check"},
                "optional": True,
            },
            {"action_id": "submit", "tool_name": "submit_patch", "arguments": {}},
        ]
    )
    return actions


def expand_plan(content: str, request: list[dict[str, str]]) -> str:
    """Resolve teacher-selected action IDs without rewriting any proposed observation."""
    response = json.loads(content)
    actions = json.loads(request[1]["content"])["literal_action_catalog"]
    by_id = {action["action_id"]: action for action in actions}
    ids = [step["action_id"] for step in response["steps"]]
    required = {action["action_id"] for action in actions if not action.get("optional")}
    if len(set(ids)) != len(ids) or set(ids) - set(by_id) or required - set(ids):
        raise ValueError("Guided plan must include each required literal action exactly once")
    if ids[-1] != "submit":
        raise ValueError("Guided submission must be last")
    first_edit = next(
        index for index, identifier in enumerate(ids) if identifier.startswith("edit_")
    )
    if any(identifier.startswith("read_") for identifier in ids[first_edit:]):
        raise ValueError("Read all required source excerpts before editing")
    if "check" in ids and ids.index("check") < max(
        index for index, identifier in enumerate(ids) if identifier.startswith("edit_")
    ):
        raise ValueError("The optional patch check must follow all edits")
    return json.dumps(
        {
            "steps": [
                {
                    "analysis": step["analysis"],
                    "tool_name": by_id[step["action_id"]]["tool_name"],
                    "arguments": by_id[step["action_id"]]["arguments"],
                }
                for step in response["steps"]
            ],
            "final": response["final"],
        },
        ensure_ascii=False,
    )


def guided_request(
    task: dict[str, Any],
    patch: str,
    base_sources: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    policy: str,
    config: CollectionConfig,
    feedback: str,
) -> list[dict[str, str]]:
    catalog = action_catalog(patch, base_sources)
    if "CommandError" in feedback and "trailing whitespace" in feedback:
        # A correct reference can contain whitespace; do not alter its verified target.
        catalog = [action for action in catalog if action["action_id"] != "check"]
    payload = {
        "original_issue": task["problem_statement"],
        "reference_production_patch": patch,
        "base_source_observations": base_sources,
        "literal_action_catalog": catalog,
        "allowed_tools": [tool for tool in tools if tool["function"]["name"] in GUIDED_TOOLS],
        "student_limits": config.student.model_dump(),
        "previous_public_execution_or_reference_equality_error": feedback,
        "privilege": "Offline teacher only. Reference attachment and private reasoning are not SFT messages.",
    }
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def response_format(request: list[dict[str, str]]) -> dict[str, Any]:
    """Constrain private teacher output to catalog selections and brief intentions."""
    actions = json.loads(request[1]["content"])["literal_action_catalog"]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "executable_demonstration",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "analysis": {"type": "string"},
                                "action_id": {"enum": [action["action_id"] for action in actions]},
                            },
                            "required": ["analysis", "action_id"],
                            "additionalProperties": False,
                        },
                    },
                    "final": {"type": "string"},
                },
                "required": ["steps", "final"],
                "additionalProperties": False,
            },
        },
    }


async def generate_plan(
    config: CollectionConfig,
    directory: Path,
    request: list[dict[str, str]],
) -> str:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.teacher_tokenizer, local_files_only=True)
    if tokenizer is None:
        raise ValueError("GLM tokenizer could not be loaded")
    encoded = tokenizer.apply_chat_template(
        request,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=config.planner_reasoning_effort,
    )
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if len(encoded) + config.planner_output_tokens + 8192 > config.teacher_context_tokens:
        raise ValueError("Reference planner input exceeds the registered context reserve")
    write_json(directory / "effective_compression_request.json", request)
    capture = ProviderCapture(directory)
    async with capture.client() as client:
        response = await client.post(
            config.endpoint + "/chat/completions",
            json={
                "model": config.model,
                "messages": request,
                "temperature": 0.2,
                "max_tokens": config.planner_output_tokens,
                "stream": False,
                "response_format": response_format(request),
                "chat_template_kwargs": {"reasoning_effort": config.planner_reasoning_effort},
            },
        )
        response.raise_for_status()
        payload = response.json()
    write_json(directory / "usage.json", capture.summary())
    if not capture.summary()["usage_complete"]:
        raise ValueError("Reference planner provider usage is incomplete")
    choice = payload["choices"][0]
    content = choice["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            "Planner returned no action content; finish_reason=" + choice["finish_reason"]
        )
    (directory / "teacher-plan.txt").write_text(content)
    expanded = expand_plan(content, request)
    (directory / "plan.txt").write_text(expanded)
    return expanded


def tool_declarations(functions: dict[str, Any]) -> list[dict[str, Any]]:
    from google.adk.models.lite_llm import (  # ty: ignore[unresolved-import]
        _function_declaration_to_tool_param,
    )
    from google.adk.tools import FunctionTool  # ty: ignore[unresolved-import]

    return [
        _function_declaration_to_tool_param(FunctionTool(function)._get_declaration())
        for function in functions.values()
    ]


def target_files(sandbox: NativeSandbox, container: str, paths: list[str]) -> dict[str, Any]:
    code = (
        "import json,pathlib,hashlib; root=pathlib.Path('/workspace'); "
        "paths=json.loads(" + repr(json.dumps(paths)) + "); "
        "assert all(not (root/p).is_symlink() and (root/p).resolve().is_relative_to(root) for p in paths); "
        "print(json.dumps({p:hashlib.sha256((root/p).read_bytes()).hexdigest() "
        "if (root/p).exists() else None for p in paths}))"
    )
    result = sandbox.exec(container, "python -c " + shlex.quote(code), timeout=60)
    if result.exit_code:
        raise ValueError("Cannot hash clean production targets")
    return json.loads(result.stdout)


def audit_reference_input(
    root: Path,
    task: dict[str, Any],
    record: dict[str, Any],
    reference: Path,
    short: Path,
    config: CollectionConfig,
) -> None:
    """Keep the privileged attachment private and bind it to the frozen production target."""
    from swegemma.budget import EvaluationBudget, HarnessLimits  # ty: ignore[unresolved-import]

    evaluator = next(
        row
        for row in map(json.loads, (root / "evaluator/tasks.jsonl").read_text().splitlines())
        if row["instance_id"] == task["instance_id"]
    )
    expected = hashlib.sha256(evaluator["patch"].encode()).hexdigest()
    if (
        record.get("mode") != "reference_guided"
        or record.get("privileged_teacher") is not True
        or digest(reference / "patch.diff") != expected
        or record["reference_patch_sha256"] != expected
    ):
        raise ValueError("Reference-guided provenance or production target changed")
    for path, key in (
        (reference / "targets.json", "reference_targets_sha256"),
        (short / "targets.json", "replay_targets_sha256"),
        (reference / "verification/result.json", "reference_verification_sha256"),
    ):
        if digest(path) != record[key]:
            raise ValueError("Reference-guided target evidence changed")
    if json.loads((reference / "targets.json").read_text()) != json.loads(
        (short / "targets.json").read_text()
    ):
        raise ValueError("Guided replay source differs from the supplied production target")
    ctx = SimpleNamespace(
        budget=EvaluationBudget(
            time_minutes=config.student.virtual_l4_seconds / 60,
            tool_calls=config.student.tool_calls,
            turns=config.student.turns,
        ),
        harness=HarnessLimits(command_timeout_seconds=config.student.command_seconds),
    )
    if record["messages"][1] != {"role": "user", "content": initial_prompt(task, ctx)}:
        raise ValueError("Student task prefix contains extra or privileged material")
    solve = json.loads((reference / "solve.json").read_text())
    if (
        solve["mode"] != "reference_guided"
        or not solve["privileged_teacher"]
        or solve["reference_patch_sha256"] != expected
        or solve["base_context_sha256"] != digest(reference / "base-context.json")
    ):
        raise ValueError("Private reference preparation lineage changed")
    request = json.loads((short / "effective_compression_request.json").read_text())
    payload = json.loads(request[1]["content"])
    feedback = payload["previous_public_execution_or_reference_equality_error"]
    plan = CompactPlan.model_validate_json((short / "plan.json").read_text())
    expected_plan = CompactPlan.model_validate_json(
        expand_plan((short / "teacher-plan.txt").read_text(), request)
    )
    if plan != expected_plan:
        raise ValueError(
            "Expanded student plan differs from the teacher's literal catalog selection"
        )
    validate_guided_plan(plan, evaluator["patch"])
    check_guided_grounding(
        plan,
        [json.loads(line) for line in (short / "tools.jsonl").read_text().splitlines()],
        evaluator["patch"],
    )
    if request != guided_request(
        task,
        evaluator["patch"],
        json.loads((reference / "base-context.json").read_text()),
        solve["tools"],
        (root / "policy/guided/planner.md").read_text(),
        config,
        feedback,
    ):
        raise ValueError("Reference planner received undeclared input material")
    if record["compression_attempt"]:
        previous = reference / f"compressed-{record['compression_attempt'] - 1}"
        failure = previous / "failure.json"
        allowed = json.loads(failure.read_text())["error"] if failure.exists() else ""
        if feedback != allowed:
            raise ValueError("Reference retry feedback is not a declared public execution error")
    elif feedback:
        raise ValueError("First reference attempt contains unexpected feedback")
    with gzip.open(short / "requests.jsonl.gz", "rt") as stream:
        requests = list(map(json.loads, stream))
    with gzip.open(short / "provider.jsonl.gz", "rt") as stream:
        responses = list(map(json.loads, stream))
    if len(requests) != 1:
        raise ValueError("Reference plan must have one fully journaled provider request")
    if (
        len(responses) != 1
        or (short / "teacher-plan.txt").read_text()
        != responses[0]["response"]["choices"][0]["message"]["content"]
    ):
        raise ValueError("Teacher action selection differs from the actual provider response")
    body = requests[0]["request"]
    if (
        body["messages"] != request
        or body["model"] != config.model
        or body["max_tokens"] != config.planner_output_tokens
        or body["chat_template_kwargs"] != {"reasoning_effort": config.planner_reasoning_effort}
        or body.get("response_format") != response_format(request)
    ):
        raise ValueError("Reference planner effective generation settings changed")


async def collect_reference_task(
    root: Path,
    task: dict[str, Any],
    config: CollectionConfig,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    iid = task["instance_id"]
    output = root / "artifacts" / iid
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "result.json"
    if checkpoint.exists():
        return json.loads(checkpoint.read_text())
    binding = manifest["bindings"][iid]
    evidence, snapshot = Path(binding["evidence"]), Path(binding["snapshot"])
    for name, expected in binding["evidence_hashes"].items():
        if digest(evidence / name) != expected:
            raise ValueError("Pinned reference environment changed")
    if digest(snapshot) != binding["snapshot_sha256"]:
        raise ValueError("Pinned reference base snapshot changed")
    evaluator = next(
        row
        for row in map(json.loads, (root / "evaluator/tasks.jsonl").read_text().splitlines())
        if row["instance_id"] == iid
    )
    sandbox = NativeSandbox(config.docker_host, digest(root / "manifest.json")[:16])
    result: dict[str, Any] = {
        "instance_id": iid,
        "accepted": False,
        "mode": "reference_guided",
        "attempts": [],
    }
    started = time.monotonic()
    reference = output / "teacher-0"
    reference.mkdir(exist_ok=True)
    try:
        candidate = json.loads((evidence / "candidate.json").read_text())
        production_patch(evaluator["patch"], set(candidate["test_paths"]))
        patch = reference / "patch.diff"
        patch.write_text(evaluator["patch"])
        image = await asyncio.to_thread(sandbox.image, evidence)
        profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
        verification = reference / "verification/result.json"
        verified = (
            json.loads(verification.read_text())
            if verification.exists()
            else await asyncio.to_thread(
                verify,
                sandbox,
                image,
                snapshot,
                task,
                evaluator,
                evidence,
                patch,
                reference / "verification",
            )
        )
        attempt: dict[str, Any] = {
            "teacher_attempt": 0,
            "solver_error": None,
            "verified": verified["passed"],
            "compressions": [],
        }
        result["attempts"].append(attempt)
        if not verified["passed"]:
            raise ValueError("Reference production patch failed clean native verification")
        container = await asyncio.to_thread(
            sandbox.start, image, snapshot, task["base_commit"], str(reference)
        )
        try:
            sandbox.prepare(container, profile.get("prepare_commands", []))
            ctx = context(config, sandbox, container, task, reference, teacher=True)
            functions = instrument_tools(ctx, reference)
            declarations = tool_declarations(functions)
            sources = [
                {"arguments": arguments, "result": functions["read_file"](**arguments)}
                for arguments in source_ranges(evaluator["patch"])
            ]
            write_json(reference / "base-context.json", sources)
            sandbox.copy_to(container, patch, "/tmp/reference.diff", bootstrap=True)
            applied = sandbox.exec(
                container, "git apply --check /tmp/reference.diff && git apply /tmp/reference.diff"
            )
            if applied.exit_code:
                raise ValueError("Reference target could not be applied to clean base")
            targets = target_files(
                sandbox, container, sorted(file.path for file in PatchSet(evaluator["patch"]))
            )
            write_json(reference / "targets.json", targets)
        finally:
            await asyncio.to_thread(sandbox.stop, container)
        preparation = {
            "mode": "reference_guided",
            "privileged_teacher": True,
            "error": None,
            "reference_patch_sha256": digest(patch),
            "tools": declarations,
            "base_context_sha256": digest(reference / "base-context.json"),
            "targets_sha256": digest(reference / "targets.json"),
        }
        write_json(reference / "solve.json", preparation)
        feedback = ""
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.gemma_tokenizer, local_files_only=True)
        if tokenizer is None:
            raise ValueError("Gemma tokenizer could not be loaded")
        for index in range(config.compression_attempts):
            short = reference / f"compressed-{index}"
            short.mkdir(exist_ok=True)
            observation: dict[str, Any] = {"attempt": index}
            attempt["compressions"].append(observation)
            try:
                request = guided_request(
                    task,
                    evaluator["patch"],
                    sources,
                    declarations,
                    (root / "policy/guided/planner.md").read_text(),
                    config,
                    feedback,
                )
                write_json(short / "compression_request.json", request)
                text = await generate_plan(config, short, request)
                plan = parse_plan(
                    text, {d["function"]["name"] for d in declarations}, config.student
                )
                validate_guided_plan(plan, evaluator["patch"])
                write_json(short / "plan.json", plan.model_dump())
                container = await asyncio.to_thread(
                    sandbox.start, image, snapshot, task["base_commit"], str(short)
                )
                try:
                    sandbox.prepare(container, profile.get("prepare_commands", []))
                    ctx = context(config, sandbox, container, task, short, teacher=False)
                    messages = [
                        {
                            "role": "system",
                            "content": (root / "policy/student/prompts/system.md").read_text(),
                        },
                        {"role": "user", "content": initial_prompt(task, ctx)},
                    ]
                    observed, seconds = execute_plan(
                        plan.steps, instrument_tools(ctx, short), messages
                    )
                    if not ctx.patch_submitted or not ctx.submitted_patch:
                        raise ValueError("Guided replay did not submit a production patch")
                    if plan.final:
                        messages.append({"role": "assistant", "content": plan.final})
                    write_json(short / "messages.json", messages)
                    write_json(short / "observations.json", observed)
                    (short / "patch.diff").write_text(ctx.submitted_patch)
                    check_guided_grounding(
                        plan,
                        [
                            json.loads(line)
                            for line in (short / "tools.jsonl").read_text().splitlines()
                        ],
                        evaluator["patch"],
                    )
                    actual = target_files(sandbox, container, sorted(targets))
                    write_json(short / "targets.json", actual)
                    if actual != targets:
                        raise ValueError(
                            "Replay did not reproduce all supplied production file contents"
                        )
                finally:
                    await asyncio.to_thread(sandbox.stop, container)
                budget = check_limits(tokenizer, messages, declarations, config.student, seconds)
                write_json(short / "budget.json", budget)
                observation["budget"] = budget
                if not budget["passed"]:
                    raise ValueError("Student budget exceeded: " + "; ".join(budget["errors"]))
            except Exception as exc:
                feedback = type(exc).__name__ + ": " + str(exc)
                observation["error"] = feedback
                write_json(
                    short / "failure.json",
                    {"error": feedback, "feedback_scope": "plan_or_public_execution_only"},
                )
                continue
            # Never place a withheld verifier exception or result into retry feedback.
            feedback = ""
            try:
                verdict = await asyncio.to_thread(
                    verify,
                    sandbox,
                    image,
                    snapshot,
                    task,
                    evaluator,
                    evidence,
                    short / "patch.diff",
                    short / "verification",
                )
                observation["verified"] = verdict["passed"]
                if not verdict["passed"]:
                    continue
            except Exception as exc:
                observation["verification_error"] = type(exc).__name__ + ": " + str(exc)
                write_json(
                    short / "verification-error.json",
                    {"controller_only": True, "error": observation["verification_error"]},
                )
                continue
            record = {
                "instance_id": iid,
                "repo": task["repo"],
                "base_commit": task["base_commit"],
                "messages": gemma_messages(messages),
                "tools": declarations,
                "budget": budget,
                "patch_sha256": digest(short / "patch.diff"),
                "replay_sha256": digest(short / "observations.json"),
                "verification_sha256": digest(short / "verification/result.json"),
                "cohort_sha256": digest(root / "manifest.json"),
                "teacher_attempt": 0,
                "compression_attempt": index,
                "mode": "reference_guided",
                "privileged_teacher": True,
                "reference_patch_sha256": digest(patch),
                "reference_preparation_sha256": digest(reference / "solve.json"),
                "reference_targets_sha256": digest(reference / "targets.json"),
                "replay_targets_sha256": digest(short / "targets.json"),
                "reference_verification_sha256": digest(verification),
                "compressor_usage_sha256": digest(short / "usage.json"),
                "loss_policy": "Assistant intentions/actions/final only; private reference prompt/reasoning excluded; real observations masked",
                "scope": manifest["isolation_scope"],
                "teacher_pretraining_overlap_unknown": True,
                "license_spdx": binding["license"],
                "encoding": training_encoding(tokenizer, messages, declarations),
            }
            write_json(short / "sft.json", record)
            result.update(accepted=True, sft=str(short / "sft.json"))
            break
    except Exception as exc:
        result["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        sandbox.close()
    result["wall_s"] = time.monotonic() - started
    write_json(checkpoint, result)
    return result
