import json

import pytest

from gemma4_agent.trajectories.history_reads import literal_history_reads
from gemma4_agent.trajectories.natural import check_observation_claims


@pytest.mark.parametrize(
    "command",
    [
        "git log --oneline -5 -- code.py",
        "cd /workspace && grep x code.py; git log --oneline",
        "git --no-pager -C /workspace log -2",
        "env GIT_OPTIONAL_LOCKS=0 git blame code.py",
        "command -- git show HEAD:code.py",
        "time -p /usr/bin/git show --stat",
        "'git' log",
        "cd /workspace && ls -la && git log --oneline -3 2>/dev/null | head",
        "git show HEAD:code.py > /tmp/earlier.py",
        "2>/dev/null command -- git blame code.py",
        "git log --oneline 2>&1 | head",
        "ls > /tmp/files; git -C /workspace log -2",
    ],
)
def test_literal_history_source_action_refuses_before_execution(command: str) -> None:
    assert literal_history_reads(command)
    pending = {
        "role": "assistant",
        "content": "Inspect earlier history.",
        "tool_calls": [
            {
                "id": "unexecuted",
                "function": {"name": "run_command", "arguments": json.dumps({"command": command})},
            }
        ],
    }
    with pytest.raises(ValueError, match="Git history reads"):
        check_observation_claims([], pending)


@pytest.mark.parametrize(
    "command",
    [
        "git diff --binary",
        "git status --porcelain",
        "git rev-parse HEAD",
        "git stash -q && git stash pop -q",
        "printf 'git log'",
        "echo git log",
        "printf ';' git log",
        "git show-ref --head",
        "git diff --binary > /tmp/patch.diff",
        "printf 'git log' 2>/dev/null",
        "echo '<' git log",
        "git status --porcelain 2>&1",
        "cat < /tmp/report.log",
    ],
)
def test_metadata_and_quoted_history_words_are_not_executed_history_reads(command: str) -> None:
    assert literal_history_reads(command) == []


def test_finite_literal_recognition_is_not_general_interpreter_or_shell_confinement() -> None:
    assert (
        literal_history_reads('python -c \'import subprocess; subprocess.run(["git","log"])\'')
        == []
    )
    assert literal_history_reads("git log\nprintf done") == []
