from itertools import count
from typing import Any

import pytest

from gemma4_agent.traces.compress import (
    hidden_test_markers,
    is_failed,
    mentions_hidden_tests,
    prune,
    reads_before_edits,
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
