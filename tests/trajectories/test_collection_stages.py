from typing import Any

import pytest

from gemma4_agent.trajectories.natural_report import natural_stage_funnel


def test_retries_count_attempts_without_inflating_task_yield() -> None:
    rows: list[dict[str, Any]] = [
        {
            "instance_id": "retry",
            "accepted": False,
            "public_attempts": [
                {"completed_stages": ["generation", "source_lineage"]},
                {"completed_stages": ["generation"]},
            ],
        },
        {"instance_id": "generation-failed", "public_attempts": [{"completed_stages": []}]},
        {"instance_id": "expert-failed", "public_attempts": []},
    ]
    report = natural_stage_funnel(rows)
    assert report["stages"]["generation"] == {"attempts": 2, "tasks": 1}
    assert report["stages"]["source_lineage"] == {"attempts": 1, "tasks": 1}
    assert report["stages"]["source_native"] == {"attempts": 0, "tasks": 0}
    assert report["attempts_without_stage_metadata"] == 0
    assert rows[0]["accepted"] is False


def test_missing_legacy_metadata_is_unknown_despite_native_or_acceptance_flags() -> None:
    rows = [{"public_attempts": [{"accepted": True, "public_native_passed": True}]}]
    report = natural_stage_funnel(rows)
    assert report["attempts_without_stage_metadata"] == 1
    assert report["stages"]["independent_audit"] == {"attempts": 0, "tasks": 0}
    assert report["stages"]["source_native"] == {"attempts": 0, "tasks": 0}


def test_completed_audit_does_not_invent_optional_preparation_receipt_stage() -> None:
    report = natural_stage_funnel(
        [{"public_attempts": [{"completed_stages": ["student_encoding", "independent_audit"]}]}]
    )
    assert report["stages"]["independent_audit"] == {"attempts": 1, "tasks": 1}
    assert report["stages"]["preparation_provenance"] == {"attempts": 0, "tasks": 0}


@pytest.mark.parametrize(
    "stages",
    [
        "generation",
        ["unknown"],
        ["generation", "generation"],
        ["replay", "generation"],
        [1],
    ],
)
def test_malformed_stage_metadata_is_not_silently_aggregated(stages: Any) -> None:
    with pytest.raises(ValueError, match=r"(?i)natural collection stage"):
        natural_stage_funnel([{"public_attempts": [{"completed_stages": stages}]}])
