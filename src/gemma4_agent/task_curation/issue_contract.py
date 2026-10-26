from typing import Literal

from pydantic import Field

from gemma4_agent.task_curation.contracts import StrictRecord
from gemma4_agent.task_curation.evidence import EvidenceRef
from gemma4_agent.task_curation.failures import TechnicalFailure


class IssueRequirement(StrictRecord):
    behavior: str = Field(min_length=1)
    evidence: EvidenceRef


class IssueContract(StrictRecord):
    status: Literal["sufficient", "insufficient"]
    reason: str = Field(min_length=1)
    requirements: list[IssueRequirement]
    implementation_hints: list[IssueRequirement]
    missing_context: list[str]


def audit_issue_contract(contract: IssueContract, issue: str) -> bool:
    lines = issue.splitlines(keepends=True)
    for item in [*contract.requirements, *contract.implementation_hints]:
        ref = item.evidence
        if ref.source != "issue" or not 1 <= ref.start_line <= ref.end_line <= len(lines):
            raise TechnicalFailure(
                "issue_contract_evidence_invalid", "Unknown original issue coordinates"
            )
        if not "".join(lines[ref.start_line - 1 : ref.end_line]).strip():
            raise TechnicalFailure("issue_contract_evidence_empty", "Issue evidence is blank")
    return (
        contract.status == "sufficient"
        and bool(contract.requirements)
        and not contract.missing_context
    )
