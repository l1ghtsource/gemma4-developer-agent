import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gemma4_agent.harnesses.assets.workbench import (
    _guard_state,
    command_workbench_main,
    create_source,
    edit_source,
    execute,
    locate,
    open_source,
    replace_lines,
    review_source,
    workbench_main,
)
from gemma4_agent.harnesses.kaggle_improvement import command_workbench_policy


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "source.py").write_text("def answer():\n    return 1\n")
    (repo / "tests").mkdir()
    (repo / "tests/test_answer.py").write_text("assert True\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "fixture"\n')
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qm",
            "base",
        ],
        cwd=repo,
        check=True,
    )
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    return repo


def test_exact_edit_rejects_invalid_syntax_and_protected_files_without_mutation(
    workspace: Path,
) -> None:
    original = (workspace / "source.py").read_bytes()
    assert "syntax_error" in edit_source(workspace, "source.py", "return 1", 'return "')
    assert (workspace / "source.py").read_bytes() == original
    assert not edit_source(workspace, "tests/test_answer.py", "True", "False")["changed"]
    assert edit_source(workspace, "source.py", "return 1", "return 2")["changed"]
    assert not review_source(workspace)["syntax_errors"]


def test_command_restores_test_and_config_changes_but_retains_source_fix_and_scaffold(
    workspace: Path,
) -> None:
    (workspace / "conftest.py").write_text("# original injected scaffold\n")
    _, state = _guard_state(workspace)
    command = "printf 'broken' > pyproject.toml; printf 'broken' > conftest.py; printf 'assert False' > tests/test_answer.py; printf 'def answer():\\n    return 2\\n' > source.py"
    result = execute(workspace, command, state)
    assert set(result["protected_files_restored"]) == {
        "pyproject.toml",
        "conftest.py",
        "tests/test_answer.py",
    }
    assert (workspace / "conftest.py").read_text() == "# original injected scaffold\n"
    assert (workspace / "pyproject.toml").read_text() == '[project]\nname = "fixture"\n'
    assert "return 2" in (workspace / "source.py").read_text()


def test_new_repository_test_is_removed_and_repeat_guard_resets_after_a_source_change(
    workspace: Path,
) -> None:
    _, state = _guard_state(workspace)
    execute(workspace, "printf 'assert False' > tests/test_new.py", state)
    assert not (workspace / "tests/test_new.py").exists()
    for _ in range(2):
        assert execute(workspace, "cat source.py", state)["exit_code"] == 0
    assert not execute(workspace, "cat source.py", state)["executed"]
    edit_source(workspace, "source.py", "return 1", "return 2")
    assert execute(workspace, "cat source.py", state)["exit_code"] == 0


def test_literal_dash_query_and_quoted_action_are_not_shell_options(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace / "source.py").write_text("# --help\ndef answer():\n    return 1\n")
    assert locate(workspace, ["--help"])["matches"][0]["path"] == "source.py"
    workbench_main(workspace, ['"locate"', "--help"])
    assert json.loads(capsys.readouterr().out)["matches"]
    assert "def answer" in open_source(workspace, "source.py", "answer")["content"]


def test_external_symlink_is_not_an_editable_repository_file(
    workspace: Path, tmp_path: Path
) -> None:
    external = tmp_path / "external.py"
    external.write_text("value = 1\n")
    (workspace / "link.py").symlink_to(external)
    with pytest.raises(ValueError, match="repository-relative"):
        edit_source(workspace, "link.py", "1", "2")
    assert external.read_text() == "value = 1\n"


def test_new_source_module_is_syntax_checked_and_never_overwrites_a_file(workspace: Path) -> None:
    assert not create_source(workspace, "package/binder.py", 'value = "')["changed"]
    assert not (workspace / "package").exists()
    assert create_source(workspace, "package/binder.py", "value = 1\n")["changed"]
    assert not create_source(workspace, "package/binder.py", "value = 2\n")["changed"]
    assert (workspace / "package/binder.py").read_text() == "value = 1\n"
    assert not create_source(workspace, "tests/test_new.py", "assert True\n")["changed"]


def test_scratch_uses_persistent_sandbox_tmp_not_the_per_command_mount(
    workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workbench_main(workspace, ["scratch", "repro.py", "print('evidence')\n"])
    response = json.loads(capsys.readouterr().out)
    assert response["path"] == "/tmp/repro.py"
    assert (tmp_path / "repro.py").read_text() == "print('evidence')\n"
    workbench_main(workspace, ["exec", "python /tmp/repro.py"])
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == 0
    assert result["stdout"] == "evidence\n"
    # SubprocessManager translates /tmp arguments before skill dispatch.
    workbench_main(workspace, ["scratch", str(tmp_path / "repro.py"), "print('updated')\n"])
    assert (tmp_path / "repro.py").read_text() == "print('updated')\n"


def test_line_edits_reject_stale_reads_and_invalid_python_without_mutation(workspace: Path) -> None:
    source = workspace / "source.py"
    original = source.read_bytes()
    sha = hashlib.sha256(original).hexdigest()[:12]
    invalid = replace_lines(workspace, "source.py", 2, 2, sha, '    return "\n')
    assert "syntax_error" in invalid
    assert source.read_bytes() == original
    assert replace_lines(workspace, "source.py", 2, 2, sha, "    return 2\n")["changed"]
    changed = source.read_bytes()
    assert not replace_lines(workspace, "source.py", 2, 2, sha, "    return 3\n")["changed"]
    assert source.read_bytes() == changed
    assert not replace_lines(workspace, "tests/test_answer.py", 1, 1, sha, "assert False\n")[
        "changed"
    ]


def test_command_source_output_has_plain_newlines_and_an_observation_sha(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    command_workbench_main(workspace, ["open", "source.py", "1", "20"])
    output = capsys.readouterr().out
    assert "\n1: def answer():\n2:     return 1\n" in output
    assert '"content"' not in output
    assert hashlib.sha256((workspace / "source.py").read_bytes()).hexdigest()[:12] in output


def test_guarded_shell_check_retains_failure_exit_and_allows_corrected_scratch_reruns(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(3):
        with pytest.raises(SystemExit) as caught:
            command_workbench_main(workspace, ["exec", "exit 7"])
        assert caught.value.code == 7
    sha = hashlib.sha256((workspace / "source.py").read_bytes()).hexdigest()[:12]
    monkeypatch.setattr("sys.stdin", io.StringIO("    return 2\n"))
    command_workbench_main(workspace, ["replace", "source.py", "2", "2", sha])
    assert "return 2" in (workspace / "source.py").read_text()


def test_packaged_bootstrap_survives_separate_commands_and_applies_observed_lines(
    workspace: Path, tmp_path: Path
) -> None:
    submission = tmp_path / "submission"
    (submission / "prompts").mkdir(parents=True)
    (submission / "agent.yaml").write_text("name: repair\ntools:\n- run_command\n- submit_patch\n")
    (submission / "prompts/system.md").write_text("Repair the user's issue.\n")
    command_workbench_policy(submission)
    sandbox = tmp_path / "sandbox"
    temporary = sandbox / "tmp"
    temporary.mkdir(parents=True)
    (sandbox / "workspace").symlink_to(workspace)
    env = os.environ | {"TMPDIR": str(temporary)}
    subprocess.run(
        [sys.executable, str(submission / "skills/command-workbench/scripts/bootstrap.py")],
        env=env,
        check=True,
    )
    helper = temporary / "gemma-tools.py"
    viewed = subprocess.run(
        [sys.executable, str(helper), "open", "source.py", "1", "20"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    sha = viewed.stdout.splitlines()[0].split()[-1]
    subprocess.run(
        [sys.executable, str(helper), "replace", "source.py", "2", "2", sha],
        input="    return 2\n",
        env=env,
        text=True,
        check=True,
    )
    assert (workspace / "source.py").read_text() == "def answer():\n    return 2\n"
    checked = subprocess.run(
        [
            sys.executable,
            str(helper),
            "exec",
            "python -c 'from source import answer; assert answer() == 2'",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
