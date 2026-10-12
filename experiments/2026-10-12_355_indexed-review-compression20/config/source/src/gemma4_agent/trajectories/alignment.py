import ast
import json
import shlex
from pathlib import Path
from typing import Any, Literal

from pydantic import Field
from unidiff import PatchSet

from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord, digest, write_json
from gemma4_agent.trajectories.guided import source_ranges
from gemma4_agent.trajectories.provider import structured_call
from gemma4_agent.trajectories.quality_probes import public_probe_versions
from gemma4_agent.trajectories.sandbox import NativeSandbox


class IssueRequirement(StrictRecord):
    identifier: str = Field(min_length=1)
    quote: str = Field(min_length=3)
    meaning: str = Field(min_length=5)
    patch_paths: list[str]


class AlignmentDecision(StrictRecord):
    decision: Literal["accept", "skip"]
    reason: str = Field(min_length=5)
    requirements: list[IssueRequirement]
    unrelated_changes: list[str]
    check_script: str


class AlignmentConfirmation(StrictRecord):
    decision: Literal["accept", "skip"]
    reason: str = Field(min_length=5)
    problems: list[str]


def validate_alignment(decision: AlignmentDecision, issue: str, patch: str) -> None:
    """Reject invented acceptance criteria and unreviewable private-data probes."""
    if decision.decision == "skip":
        return
    if not decision.requirements or decision.unrelated_changes:
        raise ValueError(
            "Accepted issue needs complete relevant requirements and no unexplained changes"
        )
    identifiers = [r.identifier for r in decision.requirements]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate issue requirement identity")
    paths = {file.path for file in PatchSet(patch)}
    for requirement in decision.requirements:
        if " ".join(requirement.quote.split()) not in " ".join(issue.split()):
            raise ValueError(
                f"Requirement {requirement.identifier!r} quote is not a contiguous verbatim "
                f"original issue excerpt: {requirement.quote!r}. Copy an exact issue span; "
                "do not concatenate excerpts or add ellipses."
            )
        if not requirement.patch_paths or not set(requirement.patch_paths) <= paths:
            raise ValueError(
                f"Requirement {requirement.identifier!r} has invalid production paths "
                f"{requirement.patch_paths!r}; allowed paths: {sorted(paths)!r}"
            )
    tree = ast.parse(decision.check_script)
    forbidden = {"open", "exec", "eval", "compile", "__import__", "input"}
    blocked_modules = {"os", "subprocess", "pathlib", "inspect", "shutil", "socket", "requests"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and (
            node.type is None
            or any(
                isinstance(part, ast.Name) and part.id in {"Exception", "BaseException"}
                for part in ast.walk(node.type)
            )
        ):
            raise ValueError(
                "Public checks must not swallow unexpected API/setup errors with broad exception handlers"
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in forbidden
        ):
            raise ValueError("Public check must use behavior APIs, not file/command introspection")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            if any(name.split(".")[0] in blocked_modules for name in names):
                raise ValueError(
                    "Public check imports an introspection or external execution module"
                )
    # This is a quality restriction, not a security boundary; the offline sandbox is the boundary.
    if any(
        word in decision.check_script.lower()
        for word in ("/tmp/production", ".git", "evaluator", "test_patch")
    ):
        raise ValueError("Public check references private controller material")


def check_observation(stdout: str, required: set[str]) -> dict[str, bool]:
    """Accept explicit Boolean assertions rather than print-only smoke checks."""
    value = json.loads(stdout.strip())
    if (
        not isinstance(value, dict)
        or set(value) != required
        or any(type(v) is not bool for v in value.values())
    ):
        raise ValueError("Public behavior check must report exactly the issue requirement Booleans")
    return value


def public_check_command(script: str) -> str:
    # The pinned w4 policy runs all commands from this actual sandbox workspace.
    return "cd /workspace && python -c " + shlex.quote(script)


def is_public_check_command(command: str, script: str) -> bool:
    """Allow only the exact script with an optional explicit actual workspace."""
    bare = "python -c " + shlex.quote(script)
    return command in {bare, public_check_command(script)}


def check_differential(versions: dict[str, Any], requirements: list[IssueRequirement]) -> None:
    expected = {r.identifier for r in requirements}
    observed = {}
    for version in ("base", "patched"):
        row = versions[version]
        if row["exit_code"] != 0 or row["timed_out"]:
            raise ValueError(
                "Public check failed to execute; setup failure is not a behavior failure"
            )
        observed[version] = check_observation(row["stdout"], expected)
    if all(observed["base"].values()) or not all(observed["patched"].values()):
        raise ValueError("Original issue lacks a demonstrated base-to-fix behavior transition")


async def judge_task(
    config: CollectionConfig,
    sandbox: NativeSandbox,
    image: str,
    snapshot: Path,
    evidence: Path,
    task: dict[str, Any],
    patch: str,
    directory: Path,
    policy: Path,
) -> dict[str, Any]:
    """Judge only original issue, production changes and clean source; labels stay outside."""
    directory.mkdir(parents=True, exist_ok=True)
    patch_file = directory / "production.diff"
    patch_file.write_text(patch)
    profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
    container = sandbox.start(image, snapshot, task["base_commit"], str(directory) + ":source")
    try:
        paths = sorted({r["filepath"] for r in source_ranges(patch)})
        reader = (
            "import json; from pathlib import Path; paths=" + repr(paths) + "; "
            "print(json.dumps([dict(filepath=p,content=Path(p).read_text()) for p in paths]))"
        )
        result = sandbox.exec(container, "python -c " + shlex.quote(reader), timeout=60)
        if result.exit_code:
            raise ValueError("Judge source inspection failed")
        sources = json.loads(result.stdout)
    finally:
        sandbox.stop(container)
    payload = {
        "original_issue": task["problem_statement"],
        "production_patch": patch,
        "actual_base_source": sources,
        "output_schema": AlignmentDecision.model_json_schema(),
    }
    write_json(directory / "inputs.json", payload)
    previous_error = ""
    for attempt in range(3):
        current = directory / f"attempt-{attempt}"
        request = [
            {"role": "system", "content": policy.read_text()},
            {
                "role": "user",
                "content": json.dumps(
                    {**payload, "previous_public_probe_error": previous_error}, ensure_ascii=False
                ),
            },
        ]
        record: dict[str, Any] = {
            "accepted": False,
            "selected_attempt": attempt,
            "production_patch_sha256": digest(patch_file),
        }
        try:
            text, _ = await structured_call(config, current / "proposal", request)
            decision = AlignmentDecision.model_validate_json(text)
            record["decision"] = decision.model_dump()
            if decision.decision == "skip":
                write_json(directory / "result.json", record)
                return record
            if decision.unrelated_changes:
                record["reason"] = "Judge identified unrelated functional changes"
                write_json(directory / "result.json", record)
                return record
            validate_alignment(decision, task["problem_statement"], patch)
            script = current / "public_check.py"
            script.write_text(decision.check_script)
            versions = public_probe_versions(
                sandbox,
                image=image,
                snapshot=snapshot,
                base=task["base_commit"],
                patch=patch_file,
                script=script,
                identity=str(current) + ":behavior",
                prepare_commands=profile.get("prepare_commands", []),
            )
            record["versions"] = versions
            write_json(current / "probes.json", versions)
            check_differential(versions, decision.requirements)
            confirmation = {
                **payload,
                "proposed_alignment": decision.model_dump(),
                "actual_public_probe_results": versions,
                "output_schema": AlignmentConfirmation.model_json_schema(),
                "instruction": "Reassess completeness, validity and source grounding of the original proposed assertions. Return only decision, reason and problems. Do not rewrite requirements or the executed script. Accept only if all issue obligations and neighboring behavior are genuinely satisfied; a Boolean transition alone is insufficient.",
            }
            text, _ = await structured_call(
                config,
                current / "confirmation",
                [
                    {"role": "system", "content": policy.read_text()},
                    {"role": "user", "content": json.dumps(confirmation, ensure_ascii=False)},
                ],
            )
            confirmed = AlignmentConfirmation.model_validate_json(text)
            record["confirmation"] = confirmed.model_dump()
            record["accepted"] = confirmed.decision == "accept" and not confirmed.problems
            write_json(directory / "result.json", record)
            return record
        except (ValueError, SyntaxError) as exc:
            previous_error = type(exc).__name__ + ": " + str(exc)
            if "versions" in record:
                previous_error += "\nActual public probe observations: " + json.dumps(
                    record["versions"], ensure_ascii=False
                )
            record["reason"] = previous_error
            write_json(current / "failure.json", record)
    write_json(directory / "result.json", record)
    return record
