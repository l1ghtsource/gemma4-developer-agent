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


def test_literal_public_script_can_be_read_only_after_its_successful_creation() -> None:
    create = {
        "tool": "run_command",
        "arguments": {"command": "cat > /tmp/check.py <<'PY'\nassert public_api()\nPY"},
        "result": {"status": "ok", "exit_code": 0, "stdout": ""},
    }
    read = {
        "tool": "run_command",
        "arguments": {"command": "cat /tmp/check.py"},
        "result": {"status": "ok", "exit_code": 0, "stdout": "assert public_api()"},
    }
    check_read_scope([create, read], set())
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([read, create], set())
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([{**create, "result": {"status": "error"}}, read], set())
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([create, {**read, "arguments": {"command": "cat /tmp/other.py"}}], set())
    failed_probe = {
        **create,
        "arguments": {"command": create["arguments"]["command"] + "\npython /tmp/check.py"},
        "result": {
            "status": "error",
            "error_type": "CommandError",
            "details": {"exit_code": 1, "stderr": "AssertionError"},
        },
    }
    check_read_scope([failed_probe, read], set())


def test_relative_owned_script_after_literal_tmp_cd_is_readable_without_behavior_credit() -> None:
    create = {
        "tool": "run_command",
        "arguments": {
            "command": "cd /tmp && cat > check_docs.py <<'EOF'\nprint('diagnostic')\nEOF\npython3 check_docs.py"
        },
        "result": {"status": "error", "error_type": "CommandError", "details": {"exit_code": 1}},
    }
    read = {
        "tool": "run_command",
        "arguments": {"command": "cd /tmp && cat check_docs.py"},
        "result": {"status": "ok", "exit_code": 0, "stdout": "print('diagnostic')"},
    }
    check_read_scope([create, read], set())
    from gemma4_agent.trajectories.shell_probes import command_probe_dependencies

    assert command_probe_dependencies(create["arguments"]["command"], {}, 0) is None
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([read, create], set())
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope(
            [
                {**create, "arguments": {"command": "false && " + create["arguments"]["command"]}},
                read,
            ],
            set(),
        )


@pytest.mark.parametrize(
    "header",
    [
        "cd /tmp && cat > ../tmp/foreign.py",
        "cd /tmp && cat > $TARGET",
        "if false; then cat > /tmp/foreign.py",
    ],
)
def test_owned_script_permission_excludes_dynamic_conditional_or_parent_paths(header: str) -> None:
    from gemma4_agent.trajectories.read_scope import leading_temporary_script

    assert not leading_temporary_script(header + " <<'EOF'\nprint('example')\nEOF")
