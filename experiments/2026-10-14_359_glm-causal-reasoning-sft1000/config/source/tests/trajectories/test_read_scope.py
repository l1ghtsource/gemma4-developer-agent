import pytest

from gemma4_agent.trajectories.read_scope import check_read_scope, literal_investigation_paths


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            "grep -n needle -A 6 /usr/local/lib/pkg/module.py | head -40",
            ["/usr/local/lib/pkg/module.py"],
        ),
        (
            "grep -rn needle /usr/local/lib/pkg/*.py | head && grep -rn needle -B 10 /usr/local/lib/pkg/base.py",
            ["/usr/local/lib/pkg/*.py", "/usr/local/lib/pkg/base.py"],
        ),
        ("rg '/usr/local/path' src/code.py", ["/workspace/src/code.py"]),
        ("grep -e '/usr/local/path' src/code.py", ["/workspace/src/code.py"]),
        ("find /wheels -name '*.py'", ["/wheels"]),
        ("cd /usr && sed -n '1,20p' library.py", ["/usr/library.py"]),
        ("/usr/bin/python -m pytest tests", []),
        ("cat <<'PY'\nprint('grep /usr')\nPY", []),
        ("grep needle src/code.py > /dev/null", []),
        ("rg --glob '*.py' '/usr/library' src", ["/workspace/src"]),
    ],
)
def test_literal_reader_paths_do_not_confuse_code_or_search_patterns(
    command: str, expected: list[str]
) -> None:
    assert literal_investigation_paths(command) == expected


def test_successful_outside_read_rejects_original_before_compression() -> None:
    row = {
        "tool": "run_command",
        "arguments": {"command": "cat /wheels/another_repository.py"},
        "result": {"status": "ok", "exit_code": 0, "stdout": "source"},
    }
    with pytest.raises(ValueError, match="fresh teacher attempt"):
        check_read_scope([row], set())
    row["result"]["status"] = "error"
    check_read_scope([row], set())


def test_only_owned_temporary_probe_reads_are_exempt() -> None:
    row = {
        "tool": "read_file",
        "arguments": {"filepath": "/tmp/checks/check.py"},
        "result": {"status": "ok", "content": "assert public_api()"},
    }
    check_read_scope([row], {"/tmp/checks/check.py"})
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([row], set())
    row["arguments"]["filepath"] = "/tmp/checks/fixture.json"
    check_read_scope([row], {"/tmp/checks/check.py"})
