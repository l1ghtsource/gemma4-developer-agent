from itertools import count
from typing import Any

import pytest

from gemma4_agent.traces.compress import (
    RewriteRequest,
    hidden_test_markers,
    is_failed,
    is_inspection,
    mentions_hidden_tests,
    prune,
    read_path,
    reads_before_edits,
    rewrite_messages,
    rewrite_text,
    shorten_reasoning,
)
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory

IDS = count()


def tool(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(f"c{next(IDS)}", name, arguments)


def step(*pairs: tuple[ToolCall, str], reasoning: str = "think") -> Step:
    return Step(reasoning, "", tuple(c for c, _ in pairs), tuple(o for _, o in pairs))


def trajectory(*steps: Step, final_text: str = "Done.") -> Trajectory:
    return Trajectory("t", "u1", tuple(steps), final_text, usages=((1, 1),), compacted=True)


CORE = "wtforms/fields/core.py"


def test_prune_keeps_the_solution_path() -> None:
    source = trajectory(
        step(
            (tool("run_command", command="grep -rn render_flag ."), f"{CORE}:10: def render_flag")
        ),
        step((tool("run_command", command="ls docs"), "index.rst conf.py")),
        step((tool("read_file", filepath=CORE), "10 def render_flag(self):\n11     return False")),
        step(
            (
                tool(
                    "edit_file",
                    filepath=f"/workspace/{CORE}",
                    old_string="return Fals",
                    new_string="return None",
                ),
                "Error: old_string not found",
            )
        ),
        step(
            (
                tool(
                    "edit_file",
                    filepath=f"/workspace/{CORE}",
                    old_string="return False",
                    new_string="return None",
                ),
                "Edited.",
            )
        ),
        step((tool("read_file", filepath=CORE), "10 def render_flag(self):\n11     return None")),
        step((tool("get_status"), '{"remaining": 10}')),
        Step("hmm", "Let me think.", (), ()),
        step((tool("run_command", command="pytest tests/test_fields.py -q"), "1 failed")),
        step((tool("run_command", command="pytest tests/test_fields.py -q"), "1 passed")),
        step((tool("submit_patch"), '{"patch_size": 10}')),
        step((tool("read_file", filepath=CORE), "after submit")),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == [
        "run_command",
        "read_file",
        "edit_file",
        "run_command",
        "submit_patch",
    ]
    assert pruned.steps[2].observations == ("Edited.",)
    assert pruned.steps[3].observations == ("1 passed",)
    assert (pruned.usages, pruned.compacted, pruned.final_text) == ((), False, "Done.")
    assert reads_before_edits(pruned)


def test_identical_reads_without_state_change_collapse() -> None:
    read = tool("read_file", filepath=CORE)
    again = ToolCall("other", "read_file", {"filepath": CORE})
    source = trajectory(
        step((read, "1 x")),
        step((again, "1 x")),
        step((tool("edit_file", filepath=CORE, old_string="x", new_string="y"), "Edited.")),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == ["read_file", "edit_file"]
    assert pruned.steps[0].tool_calls[0].id == read.id


@pytest.mark.parametrize(
    ("name", "observation", "failed"),
    [
        ("edit_file", "Error: old_string not found in file", True),
        ("read_file", '"Error: file does not exist"', True),
        ("run_command", '{"exit_code": 1, "stdout": "FAILED"}', False),
        ("run_command", "Unknown tool: search", True),
        ("read_file", "1 import os", False),
        ("write_file", '{"status": "error", "message": "denied"}', True),
    ],
)
def test_failed_call_detection(name: str, observation: str, failed: bool) -> None:
    assert is_failed(tool(name), observation) is failed


def test_edit_without_read_is_detected() -> None:
    blind = trajectory(
        step((tool("edit_file", filepath=CORE, old_string="a", new_string="b"), "Edited."))
    )
    created = trajectory(
        step((tool("write_file", filepath="pkg/new.py", content="x = 1\n"), "Written."))
    )
    via_shell = trajectory(
        step((tool("run_command", command=f"sed -n 1,40p {CORE}"), "x")),
        step((tool("edit_file", filepath=f"./{CORE}", old_string="a", new_string="b"), "Edited.")),
    )
    assert not reads_before_edits(blind)
    assert reads_before_edits(created)
    assert reads_before_edits(via_shell)


NEW_TEST_FILE = (
    "diff --git a/tests/test_new.py b/tests/test_new.py\nnew file mode 100644\n"
    "--- /dev/null\n+++ b/tests/test_new.py\n@@ -0,0 +1,2 @@\n+def test_brand_new():\n+    pass\n"
)
EXISTING_TEST_FILE = (
    "diff --git a/tests/test_fields.py b/tests/test_fields.py\n--- a/tests/test_fields.py\n"
    "+++ b/tests/test_fields.py\n@@ -1 +1,3 @@\n+def test_flags_none():\n+    pass\n"
)


def test_hidden_markers_are_new_tests_only() -> None:
    assert hidden_test_markers(NEW_TEST_FILE) == {"test_brand_new", "test_new.py"}
    assert hidden_test_markers(EXISTING_TEST_FILE) == {"test_flags_none"}


def test_mentions_of_hidden_tests_are_flagged() -> None:
    leaked = trajectory(step((tool("get_status"), "{}"), reasoning="test_flags_none should pass"))
    visible = trajectory(step((tool("get_status"), "{}"), reasoning="see tests/test_fields.py"))
    assert mentions_hidden_tests(leaked, EXISTING_TEST_FILE)
    assert not mentions_hidden_tests(visible, EXISTING_TEST_FILE)


def test_prune_keeps_last_submit() -> None:
    source = trajectory(
        step((tool("edit_file", filepath="a.py", old_string="x", new_string="y"), "Edited.")),
        step((tool("submit_patch"), '{"status": "error", "message": "nothing to submit"}')),
        step((tool("read_file", filepath="b.py"), "1 def foo")),
        step((tool("edit_file", filepath="b.py", old_string="foo", new_string="bar"), "Edited.")),
        step((tool("submit_patch"), '{"patch_size": 9}')),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == [
        "edit_file",
        "read_file",
        "edit_file",
        "submit_patch",
    ]
    assert pruned.steps[-1].observations == ('{"patch_size": 9}',)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("head -n 50 pkg/a.py", "pkg/a.py"),
        ("tail -n 20 pkg/a.py", "pkg/a.py"),
        ("head -50 pkg/a.py", "pkg/a.py"),
        ("sed -n 1,40p pkg/a.py", "pkg/a.py"),
        ("cat -n pkg/a.py", "pkg/a.py"),
        ("cd /workspace && cat ./pkg/a.py", "pkg/a.py"),
        ("grep -rn foo .", None),
    ],
)
def test_read_path_from_commands(command: str, expected: str | None) -> None:
    call = tool("run_command", command=command)
    assert read_path(call) == expected


def test_reads_before_edits_with_head() -> None:
    traj = trajectory(
        step((tool("run_command", command="head -n 50 pkg/a.py"), "1 import os\n2 import sys")),
        step(
            (
                tool(
                    "edit_file",
                    filepath="pkg/a.py",
                    old_string="import os",
                    new_string="import sys",
                ),
                "Edited.",
            )
        ),
    )
    assert reads_before_edits(traj)


def test_test_markers_with_newlines() -> None:
    patch_with_newlines = (
        "diff --git a/tests/test_fields.py b/tests/test_fields.py\n"
        "--- a/tests/test_fields.py\n"
        "+++ b/tests/test_fields.py\n"
        "@@ -1 +1,3 @@\n"
        "+def test_added():\n"
        "+    pass\n"
        "+\n"
        " def test_existing_two():\n"
        "     pass\n"
    )
    assert hidden_test_markers(patch_with_newlines) == {"test_added"}


@pytest.mark.parametrize(
    ("command", "is_insp"),
    [
        ("cat > repro.py <<'EOF'\nprint(1)\nEOF", False),
        ("ls > out.txt", False),
        ("find . -name '*.pyc' -delete", False),
        ("grep -rn foo . 2>/dev/null", True),
        ("ls src", True),
    ],
)
def test_is_inspection_checks_write_ops(command: str, is_insp: bool) -> None:
    call = tool("run_command", command=command)
    assert is_inspection(call) is is_insp


def test_prune_keeps_heredoc_writer() -> None:
    source = trajectory(
        step((tool("run_command", command="cat > repro.py <<'EOF'\nprint(1)\nEOF"), "Written")),
        step((tool("run_command", command="python repro.py"), "1")),
        step((tool("submit_patch"), '{"patch_size": 5}')),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == [
        "run_command",
        "run_command",
        "submit_patch",
    ]


def test_argument_values_only_in_dead_end_detection() -> None:
    source = trajectory(
        step((tool("read_file", filepath="other.py"), "command = 1")),
        step((tool("run_command", command="pytest -q"), "1 passed")),
        step((tool("submit_patch"), '{"patch_size": 10}')),
    )
    pruned = prune(source)
    assert [s.tool_calls[0].name for s in pruned.steps] == [
        "run_command",
        "submit_patch",
    ]


def test_shorten_reasoning_uses_only_earlier_context() -> None:
    source = trajectory(
        step((tool("read_file", filepath=CORE), "11 return False"), reasoning="long " * 50),
        step((tool("submit_patch"), "{}"), reasoning=""),
    )
    seen: list[RewriteRequest] = []

    def rewrite(request: RewriteRequest) -> str:
        seen.append(request)
        return " short "

    shortened = shorten_reasoning(source, "Flags should return None.", rewrite)
    assert [s.reasoning for s in shortened.steps] == ["short", ""]
    assert len(seen) == 1
    assert seen[0].history == ""
    assert '"read_file"' in seen[0].next_action
    assert seen[0].problem_statement == "Flags should return None."


def test_rewrite_messages_carry_issue_history_and_action() -> None:
    request = RewriteRequest(
        "Issue text", "ACTION read_file", "original", '[{"name": "edit_file"}]'
    )
    messages = rewrite_messages(request)
    assert messages[0]["role"] == "system"
    assert "Issue text" in messages[1]["content"]
    assert "original" in messages[1]["content"]
    assert "edit_file" in messages[1]["content"]


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ({"message": {"content": "Normal text."}, "finish_reason": "stop"}, "Normal text."),
        (
            {
                "message": {"content": "One. Two half"},
                "finish_reason": "length",
            },
            "One.",
        ),
    ],
)
def test_rewrite_text_handles_normal_and_truncated(choice: dict[str, Any], expected: str) -> None:
    assert rewrite_text(choice) == expected


def test_rewrite_text_truncated_without_sentence() -> None:
    choice = {"message": {"content": "no end"}, "finish_reason": "length"}
    with pytest.raises(ValueError, match="Truncated rewrite without a complete sentence"):
        rewrite_text(choice)


def test_rewrite_text_empty_content() -> None:
    choice = {"message": {"content": ""}, "finish_reason": "stop"}
    with pytest.raises(ValueError, match="Empty rewrite"):
        rewrite_text(choice)

    choice_none = {"message": {"content": None}, "finish_reason": "stop"}
    with pytest.raises(ValueError, match="Empty rewrite"):
        rewrite_text(choice_none)


def test_shorten_reasoning_maintains_no_hindsight_invariant() -> None:
    source = trajectory(
        step((tool("read_file", filepath="a.py"), "R1"), reasoning="reason1"),
        step(
            (tool("edit_file", filepath="a.py", old_string="x", new_string="y"), "R2"),
            reasoning="reason2",
        ),
        step((tool("run_command", command="pytest"), "R3"), reasoning="reason3"),
    )
    seen: list[RewriteRequest] = []

    def recording_rewrite(request: RewriteRequest) -> str:
        seen.append(request)
        return " short "

    shorten_reasoning(source, "Test issue", recording_rewrite)

    # Verify three requests were made
    assert len(seen) == 3

    # First step has no history
    assert seen[0].history == ""
    assert '"read_file"' in seen[0].next_action

    # Second step has only first result
    assert "R1" in seen[1].history
    assert "R2" not in seen[1].history
    assert '"edit_file"' in seen[1].next_action

    # Third step has first two results but not third
    assert "R1" in seen[2].history
    assert "R2" in seen[2].history
    assert "R3" not in seen[2].history
    assert '"run_command"' in seen[2].next_action
