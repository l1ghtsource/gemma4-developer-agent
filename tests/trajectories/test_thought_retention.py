import copy
from typing import cast

import pytest

from gemma4_agent.trajectories.natural import NaturalSettings, replay_generated
from gemma4_agent.trajectories.thought_retention import (
    PRIVATE_NARRATION_MARKERS,
    ThoughtRetention,
    retained_guided_thoughts,
)


@pytest.fixture
def messages() -> list[dict]:
    return [
        {"role": "system", "content": "Original policy."},
        {"role": "user", "content": "The issue includes a reference patch discussion."},
        {
            "role": "assistant",
            "content": "Inspect the actual source.",
            "reasoning_content": "The reference fix suggests a direction.\r\nRead before editing.",
            "tool_calls": [
                {
                    "id": "read",
                    "function": {"name": "read_file", "arguments": '{"filepath":"code.py"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "read",
            "name": "read_file",
            "content": '{"source":"old observation, reference solution"}',
        },
        {
            "role": "assistant",
            "reasoning_content": "The actual source shows the old value.\r\nCheck its caller.",
            "content": "Completed investigation.",
        },
    ]


@pytest.mark.parametrize("marker", PRIVATE_NARRATION_MARKERS)
def test_omission_keeps_whole_original_fields_actions_observations_and_final(
    messages: list[dict], marker: str
) -> None:
    messages[2]["reasoning_content"] = "Before.\r\n" + marker.upper() + ". After."
    before = copy.deepcopy(messages)
    projected, manifest = retained_guided_thoughts(messages, "omit_private_narration_v1")
    assert messages == before
    expected = copy.deepcopy(before)
    del expected[2]["reasoning_content"]
    assert projected == expected
    assert projected[-1] == before[-1]
    assert manifest is not None
    assert manifest["omitted_original_fields"][0]["message_index"] == 2
    assert manifest["omitted_original_fields"][0]["field"] == "reasoning_content"
    assert manifest["actions_or_observations_removed"] is False
    assert manifest["text_rewritten"] is False
    assert manifest["source_messages_sha256"] != manifest["projected_messages_sha256"]


def test_projection_is_deterministic_and_binds_the_original_omitted_bytes(
    messages: list[dict],
) -> None:
    projected, manifest = retained_guided_thoughts(messages, "omit_private_narration_v1")
    assert retained_guided_thoughts(messages, "omit_private_narration_v1") == (
        projected,
        manifest,
    )
    changed = copy.deepcopy(messages)
    changed[2]["reasoning_content"] += " Another private sentence."
    changed_projection, changed_manifest = retained_guided_thoughts(
        changed, "omit_private_narration_v1"
    )
    assert changed_projection == projected
    assert changed_manifest != manifest


def test_legacy_retains_all_text_and_no_marker_is_a_semantic_guarantee(
    messages: list[dict],
) -> None:
    same, manifest = retained_guided_thoughts(messages, "all")
    assert same == messages
    assert same is not messages
    assert manifest is None
    messages[2]["reasoning_content"] = "UnseenLibrary.INVENTED_CONSTANT is 123."
    same, manifest = retained_guided_thoughts(messages, "omit_private_narration_v1")
    assert same == messages
    assert manifest is not None
    assert not manifest["omitted_original_fields"]
    assert manifest["finite_literal_rule_not_general_private_dependence_detection"] is True
    assert manifest["fresh_replay_and_all_quality_gates_required"] is True


@pytest.mark.parametrize("index", [2, 4])
def test_assistant_content_cannot_be_rewritten_or_silently_omitted(
    messages: list[dict], index: int
) -> None:
    messages[index]["content"] = "The reference solution supplies this explanation."
    with pytest.raises(ValueError, match="remains in assistant content"):
        retained_guided_thoughts(messages, "omit_private_narration_v1")


def test_replay_reexecutes_the_unchanged_action_after_projection(messages: list[dict]) -> None:
    projected, _ = retained_guided_thoughts(messages, "omit_private_narration_v1")
    ledger = [
        {"tool": "read_file", "arguments": {"filepath": "code.py"}, "result": {"status": "ok"}}
    ]
    calls = []

    def read_file(filepath: str) -> dict:
        calls.append(filepath)
        return {"status": "ok", "source": "fresh actual observation"}

    fresh, _ = replay_generated(projected, {"read_file": read_file}, ledger)
    assert calls == ["code.py"]
    assert fresh[2] == projected[2]
    assert fresh[-1] == projected[-1]
    assert fresh[3] != projected[3]
    assert "fresh actual observation" in fresh[3]["content"]


def test_only_the_registered_guided_profile_can_request_omission(messages: list[dict]) -> None:
    assert NaturalSettings().thought_retention == "all"
    with pytest.raises(ValueError, match="full-reference teaching"):
        NaturalSettings(thought_retention="omit_private_narration_v1")
    assert NaturalSettings(
        teaching_mode="reference_solution", thought_retention="omit_private_narration_v1"
    )
    with pytest.raises(ValueError, match="Unsupported thought retention"):
        retained_guided_thoughts(messages, cast(ThoughtRetention, "arbitrary_selector"))
