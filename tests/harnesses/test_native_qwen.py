import json
import subprocess
from pathlib import Path

import pytest

from gemma4_agent.harnesses.native_qwen import export_workspace_patch, qwen_messages, qwen_settings
from gemma4_agent.harnesses.native_qwen_context import QWEN_GOAL_POLICY, qwen_goal_prompt
from gemma4_agent.harnesses.native_transport import NativeTransportError


def test_native_goal_uses_unchanged_issue_and_no_operator_task_caps() -> None:
    issue = "# Issue\n\n```python\nvalue = 'multiple  spaces'\n```\n"
    prompt = qwen_goal_prompt(issue)
    assert prompt.startswith("/goal Implement ")
    assert not prompt.startswith("/goal set ")
    assert prompt.endswith(issue)
    settings = qwen_settings("gemma", QWEN_GOAL_POLICY)
    assert settings["model"]["goalTokenBudget"] == -1
    assert settings["model"]["goalMaxTurns"] == -1
    assert settings["model"]["goalMaxActiveMinutes"] == -1
    assert settings["tools"]["toolOutputBatchBudget"] == 12000
    assert settings["modelProviders"] == qwen_settings("gemma")["modelProviders"]
    assert "maxSessionTurns" not in settings["model"]
    assert "maxToolCalls" not in settings["model"]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"type": "assistant"}],
        [{"type": "result"}, {"type": "result"}],
        [{"type": "result"}, {"type": "assistant"}],
    ],
)
def test_qwen_stream_requires_one_final_result(tmp_path: Path, messages: list[dict]) -> None:
    path = tmp_path / "trajectory.jsonl"
    path.write_text("\n".join(json.dumps(message) for message in messages))
    with pytest.raises(NativeTransportError, match="terminal result"):
        qwen_messages(path)


def test_qwen_stream_preserves_native_error_in_terminal_envelope(tmp_path: Path) -> None:
    terminal = {"type": "result", "is_error": True, "error": {"message": "Native loop detected"}}
    path = tmp_path / "trajectory.jsonl"
    path.write_text(json.dumps({"type": "assistant"}) + "\n" + json.dumps(terminal) + "\n")
    messages, result = qwen_messages(path)
    assert len(messages) == 2
    assert result == terminal


def test_qwen_export_preserves_real_index_and_includes_agent_commits_and_new_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True)

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (repo / "original.py").write_text("VALUE = 1\n")
    git("add", ".")
    git("commit", "-qm", "Base")
    base = git("rev-parse", "HEAD").strip()
    (repo / "original.py").write_text("VALUE = 2\n")
    git("commit", "-qam", "Agent commit")
    (repo / "created.py").write_text("NEW = True\n")
    index = (repo / ".git/index").read_bytes()
    original = subprocess.check_output

    def docker_command(command: list[str], **kwargs: object) -> str:
        assert command[:6] == ["docker", "exec", "-w", "/workspace", "container", "bash"]
        script = command[-1].replace("/tmp/native-qwen/export.index", str(tmp_path / "index"))
        return original(["bash", "-c", script], cwd=repo, text=True)

    monkeypatch.setattr(
        "gemma4_agent.harnesses.native_qwen.subprocess.check_output", docker_command
    )
    patch = export_workspace_patch("container", base)
    assert "+VALUE = 2" in patch
    assert "+NEW = True" in patch
    assert (repo / ".git/index").read_bytes() == index
