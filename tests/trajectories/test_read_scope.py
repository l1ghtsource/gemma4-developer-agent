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
        ("cd /usr/library && ls", ["/usr/library"]),
        ("cd /usr/library && find -maxdepth 1 -type f", ["/usr/library"]),
        ("cd /usr/library && rg needle | head -10", ["/usr/library"]),
        ("cd /usr/library && grep -rn needle", ["/usr/library"]),
        ("cd /usr/library && grep --recurs -e needle", ["/usr/library"]),
        ("cd /usr/library && grep -d recurse needle", ["/usr/library"]),
        ("cd /usr/library && grep --directories=recurse needle", ["/usr/library"]),
        ("cd /usr/library && printf 'needle' | grep -r needle", ["/usr/library"]),
        ("cd /usr/library && printf 'needle' | rg needle", []),
        ("cd /usr/library && printf 'needle' | rg --files", ["/usr/library"]),
        ("cd /usr/library && printf 'needle' | grep needle", []),
        ("cd /usr/library && head", []),
        ("rg --regexp=needle /usr/library/code.py", ["/usr/library/code.py"]),
        ("grep -eneedle /usr/library/code.py", ["/usr/library/code.py"]),
        (
            "cd /usr/library && grep -r -f /tmp/patterns.txt",
            ["/tmp/patterns.txt", "/usr/library"],
        ),
        (
            "rg --file=/tmp/patterns.txt /usr/library/code.py",
            ["/tmp/patterns.txt", "/usr/library/code.py"],
        ),
        (
            "grep -f/tmp/patterns.txt /usr/library/code.py",
            ["/tmp/patterns.txt", "/usr/library/code.py"],
        ),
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


@pytest.fixture
def owned_nested_scripts() -> dict:
    return {
        "tool": "run_command",
        "arguments": {
            "command": "mkdir -p /tmp/nk && cat > /tmp/nk/settings.py <<'EOF'\n"
            "DATABASES = {}\nEOF\ncat > /tmp/nk/check.py <<'EOF'\n"
            "assert public_api()\nEOF\npython /tmp/nk/check.py"
        },
        "result": {"status": "ok", "exit_code": 0, "stdout": ""},
    }


def test_created_nested_scripts_allow_only_their_own_directory_metadata(
    owned_nested_scripts: dict,
) -> None:
    read = {
        "tool": "run_command",
        "arguments": {
            "command": "ls -la /tmp/nk/ && head -3 /tmp/nk/settings.py && cat /tmp/nk/check.py"
        },
        "result": {"status": "ok", "exit_code": 0, "stdout": "observed files"},
    }
    check_read_scope([owned_nested_scripts, read], set())
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([read, owned_nested_scripts], set())
    failed_setup = {
        **owned_nested_scripts,
        "result": {
            "status": "error",
            "error_type": "CommandError",
            "details": {"exit_code": 1, "stderr": "mkdir: Permission denied"},
        },
    }
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([failed_setup, read], set())
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope(
            [failed_setup, {**read, "arguments": {"command": "ls -la /tmp/nk"}}], set()
        )


@pytest.mark.parametrize(
    "command",
    [
        "ls /tmp",
        "ls /tmp/other",
        "ls /tmp/nk/child",
        "ls -R /tmp/nk",
        "ls -laR /tmp/nk",
        "ls --recursive /tmp/nk",
        "ls --recurs /tmp/nk",
        "ls --dereference --recursive /tmp/nk",
        "find /tmp/nk -name '*.py'",
        "grep -r needle /tmp/nk",
        "cat /tmp/nk/foreign.py",
        "head /tmp/nk/.secret",
        "ls -la /tmp/nk && cat /usr/local/lib/python3.12/site-packages/source.py",
        "ls -la /tmp/nk && cat /tmp/nk/foreign.py",
    ],
)
def test_owned_directory_listing_never_grants_contents_or_other_directories(
    owned_nested_scripts: dict, command: str
) -> None:
    read = {
        "tool": "run_command",
        "arguments": {"command": command},
        "result": {"status": "ok", "exit_code": 0, "stdout": "source"},
    }
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([owned_nested_scripts, read], set())


@pytest.mark.parametrize(
    "header",
    [
        "mkdir -p /tmp/nk && cat > /tmp/foreign.py",
        "mkdir -p /tmp/nk && cat > /tmp/nk/../foreign.py",
        "mkdir -p /tmp/nk/../other && cat > /tmp/other/check.py",
        "mkdir -p $DIRECTORY && cat > /tmp/nk/check.py",
        "false && mkdir -p /tmp/nk && cat > /tmp/nk/check.py",
    ],
)
def test_mkdir_prefix_cannot_claim_unrelated_or_conditional_script(header: str) -> None:
    from gemma4_agent.trajectories.read_scope import leading_temporary_script

    assert not leading_temporary_script(header + " <<'EOF'\nprint('example')\nEOF")


@pytest.mark.parametrize(
    "command",
    [
        "cd /usr/library && ls",
        "cd /usr/library && find -name '*.py'",
        "cd /usr/library && rg needle",
        "cd /usr/library && grep -r needle",
        "cd /usr/library && printf 'needle' | grep -r needle",
        "cd /usr/library && printf 'needle' | rg --files",
        "rg --regexp=needle /usr/library/code.py",
        "grep -eneedle /usr/library/code.py",
    ],
)
def test_implicit_reader_directory_and_attached_patterns_cannot_hide_outside_read(
    command: str,
) -> None:
    row = {
        "tool": "run_command",
        "arguments": {"command": command},
        "result": {"status": "ok", "exit_code": 0, "stdout": "observed source"},
    }
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([row], set())


@pytest.mark.parametrize(
    "command",
    [
        "cd /workspace/src && rg needle | head -10",
        "cd /usr/library && printf 'needle' | rg needle",
        "cd /usr/library && printf 'needle' | grep needle",
        "cd /usr/library && head",
    ],
)
def test_repository_defaults_and_actual_stdin_filters_remain_allowed(command: str) -> None:
    check_read_scope(
        [
            {
                "tool": "run_command",
                "arguments": {"command": command},
                "result": {"status": "ok", "exit_code": 0, "stdout": "observed output"},
            }
        ],
        set(),
    )


def test_implicit_owned_directory_listing_does_not_allow_recursive_search(
    owned_nested_scripts: dict,
) -> None:
    row = {
        "tool": "run_command",
        "arguments": {"command": "cd /tmp/nk && ls -la"},
        "result": {"status": "ok", "exit_code": 0, "stdout": "observed names"},
    }
    check_read_scope([owned_nested_scripts, row], set())
    row["arguments"]["command"] = "cd /tmp/nk && rg needle"
    with pytest.raises(ValueError, match="outside the declared"):
        check_read_scope([owned_nested_scripts, row], set())
