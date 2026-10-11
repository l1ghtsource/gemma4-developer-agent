from dataclasses import replace
from itertools import count
from typing import Any

import pytest

from gemma4_agent.traces.compress import (
    RewriteRequest,
    hidden_test_markers,
    is_failed,
    is_inspection,
    mentions_hidden_tests,
    names_hidden_tests,
    prune,
    read_paths,
    reads_before_edits,
    rewrite_messages,
    rewrite_text,
    shorten_reasoning,
    tool_error,
)
from gemma4_agent.traces.trajectory import Step, ToolCall, Trajectory
from tests.traces.conftest import TEST_PATCH
from tests.traces.tool_results import (
    BUDGET_EXCEEDED,
    COMMAND_TIMEOUT,
    EDIT_MISS,
    SESSION_TIMEOUT,
    argument_error,
    command_failed,
    command_ok,
    edit_ok,
    error,
    ok,
    read_ok,
    submit_ok,
    write_ok,
)

IDS = count()


def tool(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(f"c{next(IDS)}", name, arguments)


def step(*pairs: tuple[ToolCall, str], reasoning: str = "think") -> Step:
    return Step(reasoning, "", tuple(c for c, _ in pairs), tuple(o for _, o in pairs))


def trajectory(*steps: Step, final_text: str = "Done.") -> Trajectory:
    return Trajectory("t", "u1", tuple(steps), final_text, usages=((1, 1),), compacted=True)


def names(trajectory: Trajectory) -> list[str]:
    return [call.name for step in trajectory.steps for call in step.tool_calls]


CORE = "wtforms/fields/core.py"


def test_prune_keeps_the_solution_path() -> None:
    edited = edit_ok(CORE, "-        return False\n+        return None\n")
    source = trajectory(
        step(
            (
                tool("run_command", command="grep -rn render_flag ."),
                command_ok(f"{CORE}:10:    def render_flag(self):\n"),
            )
        ),
        step((tool("run_command", command="ls docs"), command_ok("index.rst\nconf.py\n"))),
        step(
            (
                tool("read_file", filepath=CORE),
                read_ok(CORE, "    def render_flag(self):\n        return False\n"),
            )
        ),
        step(
            (
                tool(
                    "edit_file",
                    filepath=f"/workspace/{CORE}",
                    old_string="return Fals",
                    new_string="return None",
                ),
                EDIT_MISS,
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
                edited,
            )
        ),
        step(
            (
                tool("read_file", filepath=CORE),
                read_ok(CORE, "    def render_flag(self):\n        return None\n"),
            )
        ),
        step((tool("get_status"), ok(tool_calls_used=6, patch_submitted=False))),
        Step("hmm", "Let me think.", (), ()),
        step(
            (
                tool("run_command", command="pytest tests/test_fields.py -q"),
                command_failed(1, stdout="1 failed\n"),
            )
        ),
        step(
            (
                tool("run_command", command="pytest tests/test_fields.py -q"),
                command_ok("1 passed\n"),
            )
        ),
        step((tool("submit_patch"), submit_ok(10))),
        step((tool("read_file", filepath=CORE), read_ok(CORE, "after submit"))),
    )
    pruned = prune(source)
    assert names(pruned) == ["run_command", "read_file", "edit_file", "run_command", "submit_patch"]
    assert pruned.steps[2].observations == (edited,)
    assert pruned.steps[3].observations == (command_ok("1 passed\n"),)
    assert (pruned.usages, pruned.compacted, pruned.final_text) == ((), False, "Done.")
    assert reads_before_edits(pruned)


def test_prune_drops_recorded_summaries_and_the_final_reasoning() -> None:
    step = Step("", "", (ToolCall("c1", "submit_patch", {}),), ('{"status": "ok"}',))
    trajectory = Trajectory(
        "t",
        "s",
        (step,),
        "Done.",
        compacted=True,
        summaries=("old",),
        final_reasoning="Submitted.",
        summary_reasonings=("Summarize.",),
    )
    pruned = prune(trajectory)
    assert (pruned.compacted, pruned.summaries, pruned.summary_reasonings) == (False, (), ())
    # The scripted closing message carries no reasoning.
    assert pruned.final_reasoning == ""


def test_prune_keeps_a_failing_reproduction_and_drops_rejected_calls() -> None:
    source = trajectory(
        step(
            (
                tool("run_command", command="python repro.py"),
                command_failed(1, stderr="Traceback (most recent call last):\nAssertionError\n"),
            )
        ),
        step((tool("read_file", filepath=CORE), read_ok(CORE, "x = False\n"))),
        step(
            (
                tool("edit_file", filepath=CORE, old_string="x = False", new_string="x = None"),
                edit_ok(CORE, "-x = False\n+x = None\n"),
            )
        ),
        step(
            (
                tool("edit_file", filepath=CORE, new_string="x = 0"),
                argument_error("edit_file", "old_string"),
            )
        ),
        step((tool("run_command", command="python repro.py"), BUDGET_EXCEEDED)),
        step((tool("submit_patch"), submit_ok())),
    )
    pruned = prune(source)
    assert names(pruned) == ["run_command", "read_file", "edit_file", "submit_patch"]
    assert pruned.steps[0].tool_calls[0].arguments == {"command": "python repro.py"}


def test_identical_reads_without_state_change_collapse() -> None:
    read = tool("read_file", filepath=CORE)
    again = ToolCall("other", "read_file", {"filepath": CORE})
    content = read_ok(CORE, "x = 1\n")
    source = trajectory(
        step((read, content)),
        step((again, content)),
        step(
            (
                tool("edit_file", filepath=CORE, old_string="x = 1", new_string="x = 2"),
                edit_ok(CORE),
            )
        ),
    )
    pruned = prune(source)
    assert names(pruned) == ["read_file", "edit_file"]
    assert pruned.steps[0].tool_calls[0].id == read.id


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        (command_ok("ok\n"), None),
        (command_failed(1), "CommandError"),
        (COMMAND_TIMEOUT, "TimeoutExceeded"),
        (BUDGET_EXCEEDED, "BudgetExceeded"),
        (EDIT_MISS, "FileEditError"),
        (argument_error("edit_file", "old_string"), "ArgumentError"),
        ('{"status": "error", "error_message": "x"}', "UnknownError"),
        (read_ok("a.py", "1"), None),
        ("plain text", None),
        ('"a JSON string"', None),
        ('{"error": ""}', None),
    ],
)
def test_tool_error_reads_the_error_type(observation: str, expected: str | None) -> None:
    assert tool_error(observation) == expected


@pytest.mark.parametrize(
    ("name", "observation", "failed"),
    [
        ("run_command", command_failed(1, stdout="FAILED\n"), False),
        ("run_command", COMMAND_TIMEOUT, False),
        ("run_command", BUDGET_EXCEEDED, True),
        ("run_command", argument_error("run_command", "command"), True),
        ("run_command", command_ok("1 passed\n"), False),
        ("edit_file", EDIT_MISS, True),
        ("edit_file", argument_error("edit_file", "old_string"), True),
        ("edit_file", BUDGET_EXCEEDED, True),
        ("edit_file", edit_ok("a.py"), False),
        ("read_file", read_ok("a.py", "import os\n"), False),
        ("read_file", SESSION_TIMEOUT, True),
        ("write_file", error("FileWriteError", "denied"), True),
        ("write_file", write_ok("a.py"), False),
        ("submit_patch", submit_ok(), False),
        ("read_file", "not JSON", False),
    ],
)
def test_failed_call_detection(name: str, observation: str, failed: bool) -> None:
    assert is_failed(tool(name), observation) is failed


def test_edit_without_read_is_detected() -> None:
    blind = trajectory(
        step((tool("edit_file", filepath=CORE, old_string="a", new_string="b"), edit_ok(CORE)))
    )
    created = trajectory(
        step((tool("write_file", filepath="pkg/new.py", content="x = 1\n"), write_ok("pkg/new.py")))
    )
    via_shell = trajectory(
        step((tool("run_command", command=f"sed -n 1,40p {CORE}"), command_ok("x\n"))),
        step(
            (
                tool("edit_file", filepath=f"./{CORE}", old_string="a", new_string="b"),
                edit_ok(CORE),
            )
        ),
    )
    assert not reads_before_edits(blind)
    assert reads_before_edits(created)
    assert reads_before_edits(via_shell)


def test_files_created_by_the_agent_count_as_read() -> None:
    edit = tool("edit_file", filepath="pkg/new.py", old_string="x = 1", new_string="x = 2")
    written = trajectory(
        step(
            (
                tool("write_file", filepath="/workspace/pkg/new.py", content="x = 1\n"),
                write_ok("pkg/new.py"),
            )
        ),
        step((edit, edit_ok("pkg/new.py"))),
    )
    heredoc = trajectory(
        step(
            (
                tool("run_command", command="cat > pkg/new.py <<'EOF'\nx = 1\nEOF"),
                command_ok(),
            )
        ),
        step((edit, edit_ok("pkg/new.py"))),
    )
    other = trajectory(
        step(
            (
                tool("run_command", command="cat > repro.py <<'EOF'\nx = 1\nEOF"),
                command_ok(),
            )
        ),
        step((edit, edit_ok("pkg/new.py"))),
    )
    assert reads_before_edits(written)
    assert reads_before_edits(heredoc)
    assert not reads_before_edits(other)


def test_every_file_read_by_one_command_counts() -> None:
    source = trajectory(
        step((tool("run_command", command="cat pkg/b.py pkg/a.py"), command_ok("y = 1\n"))),
        step(
            (
                tool("edit_file", filepath="pkg/b.py", old_string="y = 1", new_string="y = 2"),
                edit_ok("pkg/b.py"),
            )
        ),
        step((tool("submit_patch"), submit_ok())),
    )
    pruned = prune(source)
    assert names(pruned) == ["run_command", "edit_file", "submit_patch"]
    assert reads_before_edits(source)


NEW_TEST_FILE = (
    "diff --git a/tests/test_new.py b/tests/test_new.py\nnew file mode 100644\n"
    "--- /dev/null\n+++ b/tests/test_new.py\n@@ -0,0 +1,2 @@\n+def test_brand_new():\n+    pass\n"
)
EXISTING_TEST_FILE = (
    "diff --git a/tests/test_fields.py b/tests/test_fields.py\n--- a/tests/test_fields.py\n"
    "+++ b/tests/test_fields.py\n@@ -1 +1,3 @@\n+def test_flags_none():\n+    pass\n"
)
NEW_SUPPORT_FILES = (
    "diff --git a/tests/sub/__init__.py b/tests/sub/__init__.py\nnew file mode 100644\n"
    "--- /dev/null\n+++ b/tests/sub/__init__.py\n@@ -0,0 +1 @@\n+\n"
    "diff --git a/tests/sub/helpers_test.py b/tests/sub/helpers_test.py\nnew file mode 100644\n"
    "--- /dev/null\n+++ b/tests/sub/helpers_test.py\n@@ -0,0 +1 @@\n+X = 1\n"
)


def test_hidden_markers_are_new_tests_only() -> None:
    assert hidden_test_markers(NEW_TEST_FILE) == {"test_brand_new", "test_new.py"}
    assert hidden_test_markers(EXISTING_TEST_FILE) == {"test_flags_none"}


def test_new_files_that_are_not_test_modules_are_marked_by_full_path() -> None:
    assert hidden_test_markers(NEW_SUPPORT_FILES) == {"tests/sub/__init__.py", "helpers_test.py"}


def thinking(text: str) -> Trajectory:
    return trajectory(step((tool("get_status"), ok()), reasoning=text))


def test_mentions_of_hidden_tests_are_flagged() -> None:
    assert mentions_hidden_tests(thinking("test_flags_none should pass"), EXISTING_TEST_FILE)
    assert not mentions_hidden_tests(thinking("see tests/test_fields.py"), EXISTING_TEST_FILE)
    assert mentions_hidden_tests(thinking("run /workspace/tests/test_new.py"), NEW_TEST_FILE)
    assert mentions_hidden_tests(thinking("check tests/sub/__init__.py"), NEW_SUPPORT_FILES)


def test_a_summary_that_names_a_hidden_test_is_flagged() -> None:
    step = Step("look", "", (ToolCall("c1", "read_file", {"filepath": "a.py"}),), ("{}",))
    clean = Trajectory("t", "s", (step,), "Done.")
    leaking = replace(clean, summaries=("Next run test_flags_none to confirm.",))
    assert not mentions_hidden_tests(clean, TEST_PATCH)
    assert mentions_hidden_tests(leaking, TEST_PATCH)


def test_reasoning_of_a_summary_or_the_final_reply_that_names_a_hidden_test_is_flagged() -> None:
    step = Step("look", "", (ToolCall("c1", "read_file", {"filepath": "a.py"}),), ("{}",))
    clean = Trajectory(
        "t",
        "s",
        (step,),
        "Done.",
        summaries=("Read a.py.",),
        final_reasoning="Submitted.",
        summary_reasonings=("Summarize the reads.",),
    )
    assert not mentions_hidden_tests(clean, TEST_PATCH)
    leaking_summary = replace(clean, summary_reasonings=("Then run test_flags_none.",))
    assert mentions_hidden_tests(leaking_summary, TEST_PATCH)
    assert mentions_hidden_tests(
        replace(clean, final_reasoning="test_flags_none passes."), TEST_PATCH
    )


def test_hidden_test_names_in_text_match_whole_words() -> None:
    assert names_hidden_tests("then run test_flags_none", TEST_PATCH)
    assert not names_hidden_tests("then run test_flags_none_extra", TEST_PATCH)
    assert not names_hidden_tests("then run test_flags_none", "")


def test_hidden_markers_match_whole_names_only() -> None:
    assert not mentions_hidden_tests(thinking("test_flags_none_extra fails"), EXISTING_TEST_FILE)
    assert not mentions_hidden_tests(thinking("edit pkg/__init__.py"), NEW_SUPPORT_FILES)
    assert not mentions_hidden_tests(thinking("my_helpers_test.py"), NEW_SUPPORT_FILES)


def test_prune_keeps_last_submit() -> None:
    source = trajectory(
        step(
            (
                tool("edit_file", filepath="a.py", old_string="x", new_string="y"),
                edit_ok("a.py"),
            )
        ),
        step(
            (
                tool("submit_patch"),
                error("GitDiffError", "git diff failed with exit code 128: fatal"),
            )
        ),
        step((tool("read_file", filepath="b.py"), read_ok("b.py", "def foo():\n"))),
        step(
            (
                tool("edit_file", filepath="b.py", old_string="foo", new_string="bar"),
                edit_ok("b.py"),
            )
        ),
        step((tool("submit_patch"), submit_ok(9))),
    )
    pruned = prune(source)
    assert names(pruned) == ["edit_file", "read_file", "edit_file", "submit_patch"]
    assert pruned.steps[-1].observations == (submit_ok(9),)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("head -n 50 pkg/a.py", {"pkg/a.py"}),
        ("tail -n 20 pkg/a.py", {"pkg/a.py"}),
        ("tail -n +20 pkg/a.py", {"pkg/a.py"}),
        ("head -50 pkg/a.py", {"pkg/a.py"}),
        ("sed -n 1,40p pkg/a.py", {"pkg/a.py"}),
        ("sed -n '/def f/,/^$/p' pkg/a.py", {"pkg/a.py"}),
        ("cat -n pkg/a.py", {"pkg/a.py"}),
        ("less pkg/a.py", {"pkg/a.py"}),
        ("cd /workspace && cat ./pkg/a.py", {"pkg/a.py"}),
        ("grep -rn foo .", set()),
        ("cat a.py b.py", {"a.py", "b.py"}),
        ("cat pkg/a.py 2>/dev/null", {"pkg/a.py"}),
        ("cat pkg/a.py 2>&1 | head -n 5", {"pkg/a.py"}),
        ("cat pkg/a.py > out.txt", {"pkg/a.py"}),
        ("cat pkg/a.py >> out.txt", {"pkg/a.py"}),
        ("cat < pkg/a.py", set()),
        ("nl -ba pkg/a.py | sed -n '10,20p'", {"pkg/a.py"}),
        ("head -n 5 a.py || cat b.py; tail c.py", {"a.py", "b.py", "c.py"}),
        ("cat a.py\ncat b.py", {"a.py", "b.py"}),
        ("cat > repro.py <<'EOF'\nprint(open('a.py').read())\nEOF", set()),
        ("cat > r.py <<'EOF'\n# don't stop\ncat x.py\nEOF\ncat r.py", {"r.py"}),
        ("python -c 'print(1)'", set()),
    ],
)
def test_read_paths_from_commands(command: str, expected: set[str]) -> None:
    assert read_paths(tool("run_command", command=command)) == expected


def test_read_paths_of_read_file() -> None:
    assert read_paths(tool("read_file", filepath="/workspace/pkg/a.py")) == {"pkg/a.py"}
    assert read_paths(tool("edit_file", filepath="pkg/a.py")) == set()


def test_reads_before_edits_with_head() -> None:
    traj = trajectory(
        step((tool("run_command", command="head -n 50 pkg/a.py"), command_ok("import os\n"))),
        step(
            (
                tool(
                    "edit_file",
                    filepath="pkg/a.py",
                    old_string="import os",
                    new_string="import sys",
                ),
                edit_ok("pkg/a.py"),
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
        step(
            (
                tool("run_command", command="cat > repro.py <<'EOF'\nprint(1)\nEOF"),
                command_ok(),
            )
        ),
        step((tool("run_command", command="python repro.py"), command_ok("1\n"))),
        step((tool("submit_patch"), submit_ok(5))),
    )
    assert names(prune(source)) == ["run_command", "run_command", "submit_patch"]


def test_argument_values_only_in_dead_end_detection() -> None:
    source = trajectory(
        step((tool("read_file", filepath="other.py"), "command = 1")),
        step((tool("run_command", command="pytest -q"), "1 passed")),
        step((tool("submit_patch"), '{"patch_size": 10}')),
    )
    assert names(prune(source)) == ["run_command", "submit_patch"]


def test_dead_end_tokens_come_from_decoded_results() -> None:
    source = trajectory(
        step((tool("run_command", command="ls"), command_ok("README.md\nsetup.py\n"))),
        step(
            (
                tool("read_file", filepath="setup.py"),
                read_ok("setup.py", "from setuptools import setup\n"),
            )
        ),
        step(
            (
                tool(
                    "edit_file",
                    filepath="setup.py",
                    old_string="from setuptools import setup",
                    new_string="from setuptools import find_packages, setup",
                ),
                edit_ok("setup.py"),
            )
        ),
        step((tool("submit_patch"), submit_ok())),
    )
    assert names(prune(source)) == ["run_command", "read_file", "edit_file", "submit_patch"]


def test_dead_end_tokens_include_the_output_of_a_failed_command() -> None:
    listing = command_failed(
        2,
        stdout="setup.py\n",
        stderr="ls: cannot access 'missing.txt': No such file or directory\n",
    )
    source = trajectory(
        step((tool("run_command", command="ls setup.py missing.txt"), listing)),
        step(
            (
                tool("edit_file", filepath="setup.py", old_string="a", new_string="b"),
                edit_ok("setup.py"),
            )
        ),
        step((tool("submit_patch"), submit_ok())),
    )
    assert names(prune(source)) == ["run_command", "edit_file", "submit_patch"]


def test_dead_end_tokens_ignore_json_keys() -> None:
    source = trajectory(
        step((tool("run_command", command="ls"), command_ok("docs\n"))),
        step(
            (tool("run_command", command="python -c 'import sys; print(sys.stdout)'"), command_ok())
        ),
        step((tool("submit_patch"), submit_ok())),
    )
    assert names(prune(source)) == ["run_command", "submit_patch"]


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
