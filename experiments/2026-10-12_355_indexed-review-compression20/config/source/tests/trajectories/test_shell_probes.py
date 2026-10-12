import subprocess

import pytest

from gemma4_agent.trajectories.evidence_compression import observed_check_indices
from gemma4_agent.trajectories.sandbox import check_replay_tool_error
from gemma4_agent.trajectories.shell_probes import probe_dependencies


def command_row(command: str, exit_code: int = 0) -> dict:
    return {
        "tool": "run_command",
        "arguments": {"command": command},
        "result": {"status": "ok", "exit_code": exit_code},
    }


def creation(path: str, body: str) -> str:
    return f"cat > {path} <<'PY'\n{body}\nPY"


def test_real_shell_creation_execution_and_literal_recovery(tmp_path):
    path = "/tmp/check_trajectory_probe.py"
    commands = [
        creation(path, "assert 3 == 4"),
        f"python {path}",
        f"python - <<'PY'\np = '{path}'\ns = open(p).read()\n"
        "s = s.replace('3 == 4', '3 == 3')\nopen(p, 'w').write(s)\nPY",
        f"python {path}",
    ]
    # Use a temporary directory for actual execution, retaining literal /tmp in the ledger.
    rows = []
    for command in commands:
        actual = command.replace(path, str(tmp_path / "probe.py"))
        completed = subprocess.run(["sh", "-c", actual], capture_output=True, check=False)
        rows.append(command_row(command, completed.returncode))
    assert [row["result"]["exit_code"] for row in rows] == [0, 1, 0, 0]
    assert observed_check_indices(rows) == {1, 3}
    assert probe_dependencies(rows) == {1: {0}, 3: {0, 2}}


@pytest.mark.parametrize(
    "commands",
    [
        ["python /tmp/probe.py", creation("/tmp/probe.py", "assert True")],
        [f'echo "{creation("/tmp/probe.py", "assert True")}"', "python /tmp/probe.py"],
        ["false && " + creation("/tmp/probe.py", "assert True"), "python /tmp/probe.py"],
        [
            creation("/tmp/probe.py", "assert True"),
            "sed -i 's/assert/print/' /tmp/probe.py",
            "python /tmp/probe.py",
        ],
        [
            creation("/tmp/probe.py", "assert True"),
            "python -c \"open('/tmp/probe.py', 'w').write(input())\"",
            "python /tmp/probe.py",
        ],
    ],
)
def test_unobserved_future_quoted_or_unmodelled_script_does_not_qualify(commands):
    assert observed_check_indices([command_row(command) for command in commands]) == set()


def test_creation_and_execution_in_one_action_and_multiline_read_only_python():
    rows = [
        command_row(creation("/tmp/probe.py", "assert True") + "\npython /tmp/probe.py"),
        command_row('python -c "\nimport sys\nprint(sys.version)\n"'),
        command_row("python /tmp/probe.py"),
    ]
    assert probe_dependencies(rows) == {0: {0}, 2: {0}}


def test_no_new_command_error_is_accepted_as_a_successful_original():
    with pytest.raises(ValueError, match="introduced a new failure"):
        check_replay_tool_error(
            {"status": "ok", "exit_code": 1}, None, expected_command_failure=False
        )
    with pytest.raises(ValueError, match="introduced a new failure"):
        check_replay_tool_error(
            {"status": "ok", "exit_code": 0, "stderr": "fatal: missing file"},
            None,
            expected_command_failure=False,
        )
    check_replay_tool_error({"status": "ok", "exit_code": 1}, None, expected_command_failure=True)
