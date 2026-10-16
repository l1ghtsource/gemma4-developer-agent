import base64
import hashlib
import json
from copy import deepcopy
from typing import cast

import pytest

from gemma4_agent.trajectories.revision_receipts import (
    REVISION_OPERATIONS,
    CompletedRevisionObservation,
    RevisionJournalBinding,
    RevisionReceipt,
    validate_revision_receipt,
)


@pytest.fixture
def receipt_data() -> dict:
    return {
        "receipt_id": "declared-synthetic-receipt",
        "producer_registration_sha256": "a" * 64,
        "producer_source_sha256": "b" * 64,
        "workspace_instance_id": "declared-synthetic-workspace",
        "observation_started_monotonic_ns": 110,
        "observation_finished_monotonic_ns": 190,
        "collection_status": "complete",
        "observations": [
            {
                "operation_id": operation,
                "state": "completed",
                "exit_code": 0,
                "stdout_b64": "",
                "stderr_b64": "",
                "timed_out": False,
                "truncated": False,
            }
            for operation in REVISION_OPERATIONS
        ],
    }


@pytest.fixture
def journal_binding(receipt_data) -> RevisionJournalBinding:
    return binding_for(json.dumps(receipt_data).encode(), receipt_data)


def binding_for(raw: bytes, data: dict) -> RevisionJournalBinding:
    return RevisionJournalBinding(
        receipt_sha256=hashlib.sha256(raw).hexdigest(),
        receipt_id=data["receipt_id"],
        producer_registration_sha256=data["producer_registration_sha256"],
        producer_source_sha256=data["producer_source_sha256"],
        workspace_instance_id=data["workspace_instance_id"],
        journal_started_monotonic_ns=100,
        journal_finished_monotonic_ns=200,
    )


def check_data(data: dict, binding: RevisionJournalBinding) -> RevisionReceipt:
    raw = json.dumps(data).encode()
    return validate_revision_receipt(
        raw, binding.model_copy(update={"receipt_sha256": hashlib.sha256(raw).hexdigest()})
    )


def test_complete_metadata_preserves_untrusted_binary_output_and_nonzero_exit(
    receipt_data, journal_binding
):
    output = b"\x00\xffname\r\n$(untrusted)\x00"
    receipt_data["observations"][2]["stdout_b64"] = base64.b64encode(output).decode()
    receipt_data["observations"][2]["exit_code"] = 1
    before = deepcopy(receipt_data)
    result = check_data(receipt_data, journal_binding)
    assert result.model_dump(mode="json") == before
    assert isinstance(result.observations[2], CompletedRevisionObservation)
    assert base64.b64decode(result.observations[2].stdout_b64) == output
    assert not ({"on_base", "accept", "verified_run"} & RevisionReceipt.model_fields.keys())


def test_digest_binds_original_bytes_not_equivalent_reencoded_json(receipt_data, journal_binding):
    with pytest.raises(ValueError, match="bytes differ"):
        validate_revision_receipt(json.dumps(receipt_data, indent=2).encode(), journal_binding)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("receipt_id", "other-receipt"),
        ("workspace_instance_id", "other-workspace"),
        ("producer_registration_sha256", "c" * 64),
        ("producer_source_sha256", "d" * 64),
    ],
)
def test_digest_alone_cannot_replace_independent_identity_binding(
    receipt_data, journal_binding, field, value
):
    receipt_data[field] = value
    with pytest.raises(ValueError, match="identity differs"):
        check_data(receipt_data, journal_binding)


@pytest.mark.parametrize(("start", "finish"), [(191, 190), (99, 190), (110, 201)])
def test_reversed_or_outside_intervals_refuse(receipt_data, journal_binding, start, finish):
    receipt_data["observation_started_monotonic_ns"] = start
    receipt_data["observation_finished_monotonic_ns"] = finish
    with pytest.raises(ValueError, match="interval"):
        check_data(receipt_data, journal_binding)


def test_reversed_journal_interval_refuses_even_with_matching_receipt_bytes(
    receipt_data, journal_binding
):
    binding = journal_binding.model_copy(
        update={"journal_started_monotonic_ns": 201, "journal_finished_monotonic_ns": 100}
    )
    with pytest.raises(ValueError, match="interval"):
        check_data(receipt_data, binding)


@pytest.mark.parametrize("change", ["missing", "duplicate", "reordered", "unknown"])
def test_slot_inventory_cannot_be_omitted_substituted_or_reordered(
    receipt_data, journal_binding, change
):
    slots = receipt_data["observations"]
    if change == "missing":
        slots.pop()
    elif change == "duplicate":
        slots[1] = deepcopy(slots[0])
    elif change == "reordered":
        slots[0], slots[1] = slots[1], slots[0]
    else:
        slots[0]["operation_id"] = "run_command"
    with pytest.raises(ValueError, match=r"operation|observations"):
        check_data(receipt_data, journal_binding)


@pytest.mark.parametrize("cause", ["timed_out", "truncated", "unstarted"])
def test_incomplete_capture_is_retained_and_cannot_claim_complete(
    receipt_data, journal_binding, cause
):
    if cause == "unstarted":
        receipt_data["observations"][0] = {
            "operation_id": REVISION_OPERATIONS[0],
            "state": "unstarted",
            "reason": "Declared synthetic collection stopped.",
        }
    else:
        receipt_data["observations"][0][cause] = True
    with pytest.raises(ValueError, match="collection status"):
        check_data(receipt_data, journal_binding)
    receipt_data["collection_status"] = "incomplete"
    result = check_data(receipt_data, journal_binding)
    assert result.model_dump(mode="json") == receipt_data


def test_incomplete_label_needs_missing_or_partial_capture(receipt_data, journal_binding):
    receipt_data["collection_status"] = "incomplete"
    with pytest.raises(ValueError, match="collection status"):
        check_data(receipt_data, journal_binding)


@pytest.mark.parametrize("encoded", ["Zh==", "Zm9=", "Zg==\n", "Zg", "!!!!", "é"])
def test_noncanonical_or_malformed_output_bytes_refuse(receipt_data, journal_binding, encoded):
    receipt_data["observations"][0]["stdout_b64"] = encoded
    with pytest.raises(ValueError, match=r"base64|padding|data characters|ASCII"):
        check_data(receipt_data, journal_binding)


@pytest.mark.parametrize(("size", "allowed"), [(65_536, True), (65_537, False)])
def test_decoded_byte_budget_is_checked_after_base64(receipt_data, journal_binding, size, allowed):
    receipt_data["observations"][0]["stdout_b64"] = base64.b64encode(b"x" * size).decode()
    if allowed:
        check_data(receipt_data, journal_binding)
    else:
        with pytest.raises(ValueError, match="byte budget"):
            check_data(receipt_data, journal_binding)


@pytest.mark.parametrize("mutation", ["bool_clock", "bool_exit", "coerced_flag", "extra_command"])
def test_types_and_closed_fields_refuse_ambiguous_or_executable_payloads(
    receipt_data, journal_binding, mutation
):
    if mutation == "bool_clock":
        receipt_data["observation_started_monotonic_ns"] = True
    elif mutation == "bool_exit":
        receipt_data["observations"][0]["exit_code"] = False
    elif mutation == "coerced_flag":
        receipt_data["observations"][0]["timed_out"] = "false"
    else:
        receipt_data["command"] = "declared payload; never dispatched"
    with pytest.raises(ValueError, match=r"valid integer|valid boolean|Extra inputs"):
        check_data(receipt_data, journal_binding)


@pytest.mark.parametrize("variant", ["duplicate", "escaped_duplicate", "nested_duplicate", "nan"])
def test_original_json_ambiguities_refuse_before_model_parsing(receipt_data, variant):
    text = json.dumps(receipt_data)
    if variant == "duplicate":
        text = text.replace('"receipt_id":', '"receipt_id": "other", "receipt_id":', 1)
    elif variant == "escaped_duplicate":
        text = text.replace('"receipt_id":', '"receipt_id": "other", "receipt_\\u0069d":', 1)
    elif variant == "nested_duplicate":
        text = text.replace('"exit_code":', '"exit_code": 1, "exit_code":', 1)
    else:
        text = text.replace('"exit_code": 0', '"exit_code": NaN', 1)
    raw = text.encode()
    with pytest.raises(ValueError, match=r"duplicate JSON key|numeric constant"):
        validate_revision_receipt(raw, binding_for(raw, receipt_data))


def test_self_supplied_matching_context_is_not_an_origin_or_revision_proof(receipt_data):
    raw = json.dumps(receipt_data).encode()
    result = validate_revision_receipt(raw, binding_for(raw, receipt_data))
    assert result.collection_status == "complete"
    assert isinstance(result.observations[0], CompletedRevisionObservation)
    assert result.observations[0].stdout_b64 == ""
    # All bytes and expectations here are invented test data; no observation occurred.
    assert result.model_dump(mode="json") == receipt_data


@pytest.mark.parametrize("variant", ["text", "oversize", "invalid_utf8"])
def test_original_byte_boundary_refuses_nonbytes_or_unbounded_input(receipt_data, variant):
    raw = json.dumps(receipt_data).encode()
    if variant == "text":
        candidate = raw.decode()
    elif variant == "oversize":
        candidate = b" " * 2_000_001
    else:
        candidate = b"\xff"
    binding = binding_for(candidate if isinstance(candidate, bytes) else raw, receipt_data)
    with pytest.raises(ValueError, match=r"bounded original bytes|utf-8"):
        validate_revision_receipt(cast(bytes, candidate), binding)
