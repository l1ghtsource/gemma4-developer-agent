import base64
import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

REVISION_OPERATIONS = (
    "head_identity",
    "porcelain_status",
    "worktree_diff_status",
    "index_diff_status",
    "untracked_paths",
    "ignored_untracked_paths",
)
RevisionOperation = Literal[
    "head_identity",
    "porcelain_status",
    "worktree_diff_status",
    "index_diff_status",
    "untracked_paths",
    "ignored_untracked_paths",
]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identity = Annotated[str, Field(min_length=1, max_length=160)]
Clock = Annotated[int, Field(ge=0)]


class RevisionJournalBinding(BaseModel):
    """Expected metadata supplied independently by the trusted harness journal owner."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    receipt_sha256: Digest
    receipt_id: Identity
    producer_registration_sha256: Digest
    producer_source_sha256: Digest
    workspace_instance_id: Identity
    journal_started_monotonic_ns: Clock
    journal_finished_monotonic_ns: Clock


class CompletedRevisionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    operation_id: RevisionOperation
    state: Literal["completed"]
    exit_code: Annotated[int, Field(ge=0, le=255)]
    stdout_b64: Annotated[str, Field(max_length=87384)]
    stderr_b64: Annotated[str, Field(max_length=87384)]
    timed_out: bool
    truncated: bool


class UnstartedRevisionObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    operation_id: RevisionOperation
    state: Literal["unstarted"]
    reason: Annotated[str, Field(min_length=1, max_length=1000)]


RevisionObservation = Annotated[
    CompletedRevisionObservation | UnstartedRevisionObservation, Field(discriminator="state")
]


class RevisionReceipt(BaseModel):
    """Consistent capture metadata, without a revision or execution-support verdict."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    receipt_id: Identity
    producer_registration_sha256: Digest
    producer_source_sha256: Digest
    workspace_instance_id: Identity
    observation_started_monotonic_ns: Clock
    observation_finished_monotonic_ns: Clock
    collection_status: Literal["complete", "incomplete"]
    observations: Annotated[tuple[RevisionObservation, ...], Field(min_length=6, max_length=6)]


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Refuse duplicate decoded keys, including escaped spellings of an existing key."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Revision receipt contains a duplicate JSON key")
        result[key] = value
    return result


def refuse_json_constant(value: str) -> object:
    raise ValueError("Revision receipt contains a non-JSON numeric constant")


def validate_revision_receipt(raw: bytes, binding: RevisionJournalBinding) -> RevisionReceipt:
    """Check original bytes against independently obtained journal metadata, without I/O.

    The caller owns trusted journal acquisition and the shared monotonic clock domain.
    Supplying an untrusted binding does not authenticate a receipt. This function never
    collects observations, dispatches commands or associates a receipt with program execution.
    """
    if type(raw) is not bytes or len(raw) > 2_000_000:
        raise ValueError("Revision receipt requires bounded original bytes")
    if hashlib.sha256(raw).hexdigest() != binding.receipt_sha256:
        raise ValueError("Revision receipt bytes differ from the trusted journal digest")
    text = raw.decode("utf-8")
    json.loads(text, object_pairs_hook=unique_json_object, parse_constant=refuse_json_constant)
    receipt = RevisionReceipt.model_validate_json(text)
    for field in (
        "receipt_id",
        "producer_registration_sha256",
        "producer_source_sha256",
        "workspace_instance_id",
    ):
        if getattr(receipt, field) != getattr(binding, field):
            raise ValueError("Revision receipt identity differs from the trusted journal binding")
    if not (
        binding.journal_started_monotonic_ns
        <= receipt.observation_started_monotonic_ns
        <= receipt.observation_finished_monotonic_ns
        <= binding.journal_finished_monotonic_ns
    ):
        raise ValueError("Revision receipt interval is outside the ordered journal interval")
    if tuple(slot.operation_id for slot in receipt.observations) != REVISION_OPERATIONS:
        raise ValueError("Revision receipt must retain every fixed operation in order")
    complete = True
    for slot in receipt.observations:
        if isinstance(slot, UnstartedRevisionObservation):
            if not slot.reason.strip():
                raise ValueError("Unstarted revision operation requires a nonempty reason")
            complete = False
            continue
        for encoded in (slot.stdout_b64, slot.stderr_b64):
            decoded = base64.b64decode(encoded, validate=True)
            if base64.b64encode(decoded).decode("ascii") != encoded:
                raise ValueError("Revision receipt output requires canonical base64 bytes")
            if len(decoded) > 65_536:
                raise ValueError("Revision receipt output exceeds the fixed byte budget")
        complete = complete and not slot.timed_out and not slot.truncated
    if (receipt.collection_status == "complete") != complete:
        raise ValueError("Revision receipt collection status contradicts its capture metadata")
    return receipt
