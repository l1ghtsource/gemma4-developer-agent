import hashlib
import json
import re
from copy import deepcopy
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import Field
from unidiff import PatchSet

from gemma4_agent.trajectories.contracts import StrictRecord


class LocalizationHint(StrictRecord):
    schema_version: Literal["reference_localization_hint_v1"] = "reference_localization_hint_v1"
    instance_id: str
    repo: str
    base_commit: str
    issue_sha256: str
    reference_patch_sha256: str
    paths: list[str] = Field(min_length=1, max_length=8)


class ReferenceSolutionHint(StrictRecord):
    schema_version: Literal["reference_solution_hint_v1"] = "reference_solution_hint_v1"
    instance_id: str
    repo: str
    base_commit: str
    issue_sha256: str
    reference_patch_sha256: str
    production_reference: str = Field(min_length=1, max_length=65536)


class StrategyInstructionHint(StrictRecord):
    schema_version: Literal["reference_strategy_hint_v2"] = "reference_strategy_hint_v2"
    instance_id: str
    repo: str
    base_commit: str
    issue_sha256: str
    reference_patch_sha256: str
    instruction: str = Field(min_length=1, max_length=1400)
    generator_request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generator_answer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    instruction_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


type TeachingHint = LocalizationHint | ReferenceSolutionHint | StrategyInstructionHint
type TeachingMode = Literal[
    "unassisted", "reference_localization", "reference_solution", "reference_strategy"
]


def require_hint_task(hint: TeachingHint, task: dict[str, Any]) -> None:
    """Bind private guidance to the exact original task, not a similarly named issue."""
    if (
        any(getattr(hint, key) != task[key] for key in ["instance_id", "repo", "base_commit"])
        or hint.issue_sha256 != hashlib.sha256(task["problem_statement"].encode()).hexdigest()
    ):
        raise ValueError("Teaching hint belongs to a different task or issue")


def localization_hint(task: dict[str, Any], production_patch: str) -> LocalizationHint:
    """Extract filenames from modified production files, without code or hunk locations."""
    from gemma4_agent.trajectories.verifier import production_patch as require_production_patch

    require_production_patch(production_patch, set())
    paths = list(
        dict.fromkeys(file.path for file in PatchSet(production_patch) if file.is_modified_file)
    )
    if not 1 <= len(paths) <= 8:
        raise ValueError("Localization teaching requires one to eight modified production paths")
    for path in paths:
        if (
            PurePosixPath(path).is_absolute()
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or not re.fullmatch(r"[A-Za-z0-9_./-]+", path)
        ):
            raise ValueError("Localization hint contains an unsupported production path")
    return LocalizationHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(production_patch.encode()).hexdigest(),
        paths=paths,
    )


def build_teaching_hint(
    task: dict[str, Any], production_patch: str, mode: TeachingMode
) -> TeachingHint | None:
    """Keep weak and full-reference teaching as separately declared data methods."""
    if mode == "unassisted":
        return None
    if mode == "reference_localization":
        return localization_hint(task, production_patch)
    if mode == "reference_strategy":
        raise ValueError("Strategy guidance requires a separately recorded generator call")
    if mode != "reference_solution":
        raise ValueError("Unsupported teaching mode")
    from gemma4_agent.trajectories.verifier import production_patch as require_production_patch

    require_production_patch(production_patch, set())
    return ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(production_patch.encode()).hexdigest(),
        production_reference=production_patch,
    )


def hint_mode(hint: TeachingHint | None) -> TeachingMode:
    if hint is None:
        return "unassisted"
    if isinstance(hint, StrategyInstructionHint):
        return "reference_strategy"
    return "reference_localization" if isinstance(hint, LocalizationHint) else "reference_solution"


def hint_training_method(hint: TeachingHint) -> str:
    if isinstance(hint, StrategyInstructionHint):
        return "privileged_strategy_distillation_diagnostic_only"
    return (
        "privileged_localization_distillation"
        if isinstance(hint, LocalizationHint)
        else "privileged_reference_distillation"
    )


def teacher_generation_messages(
    messages: list[dict[str, Any]], hint: TeachingHint | None
) -> list[dict[str, Any]]:
    """Declare teacher-only guidance in actual requests; keep the student prefix unchanged."""
    result = deepcopy(messages)
    if hint is None:
        return result
    if (
        not result
        or result[0].get("role") != "system"
        or not isinstance(result[0].get("content"), str)
    ):
        raise ValueError("Guided teaching requires a textual system policy")
    if isinstance(hint, StrategyInstructionHint):
        result[0]["content"] += (
            "\n\nOFFLINE INVESTIGATION-GUIDED TEACHING VARIANT\n"
            "This registered diagnostic supplies one private investigation instruction, "
            "overriding any earlier statement that no private guidance exists. It was derived "
            "from a production reference, but that reference, hidden tests and verifier feedback "
            "are not supplied to you. The instruction is a proposed direction, not source or "
            "execution evidence. Read actual code and callers before asserting their contents; "
            "test a proposed mechanism before claiming its result. Keep navigation and edit "
            "intentions prospective. Ground every factual statement in the original issue and "
            "earlier actual observations, including the precise cause of a failed command. "
            "Retain failure output and actual exit status when checking behavior. Your original "
            "online reasoning/actions/final will be reviewed without this private block; do not "
            "narrate the instruction, a reference or an unseen implementation as evidence.\n"
            "<private_investigation_instruction>\n"
            + hint.instruction
            + "\n</private_investigation_instruction>"
        )
        return result
    if isinstance(hint, ReferenceSolutionHint):
        result[0]["content"] += (
            "\n\nOFFLINE REFERENCE-GUIDED TEACHING VARIANT\n"
            "This registered variant supplies a private production reference, overriding any "
            "earlier statement that no private guidance exists. No hidden test patch or verifier "
            "feedback is supplied. Use the reference to guide your investigation, but read actual "
            "source and callers, explain the observed cause, implement through ordinary edit tools "
            "and execute issue-derived behavior checks yourself. Do not apply the reference as a "
            "shell patch or use it as proof of an execution result. Your unchanged online "
            "reasoning/actions/final may be distilled without this teacher-only block. Ground "
            "every factual claim in the original issue and your actual tool observations. Do not "
            "narrate the reference or claim an unseen implementation was observed.\n"
            "<private_production_reference>\n"
            + hint.production_reference
            + "\n</private_production_reference>"
        )
        return result
    result[0]["content"] += (
        "\n\nOFFLINE LOCALIZATION-GUIDED TEACHING VARIANT\n"
        "This registered variant supplies private filenames derived from a production reference. "
        "It overrides any earlier statement that no private guidance exists. "
        "The hint supplies no source code, fix, hunk positions, test results or behavior proof. "
        "Use it only to decide where to investigate. Read actual source and callers, derive the "
        "cause from the issue and your observations, implement and check the behavior yourself. "
        "Treat every suggested mechanism as unverified until observed. "
        "Your unchanged reasoning/actions/final may be distilled without this teacher-only block; "
        "therefore factual claims must be supported by the original issue and actual tool results. "
        "A navigation decision needs no invented claim that you already read the file. "
        "Do not narrate the reference, hint or an unseen implementation.\n"
        "Suggested investigation paths: " + json.dumps(hint.paths)
    )
    return result
