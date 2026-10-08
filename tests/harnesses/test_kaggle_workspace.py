from pathlib import Path

import pytest

from gemma4_agent.harnesses.assets import workspace_root


def test_skill_dispatch_temporary_directory_resolves_its_sandbox_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "sandbox/tmp/skill/scripts/tools.py"
    script.parent.mkdir(parents=True)
    workspace = tmp_path / "sandbox/workspace"
    workspace.mkdir()
    monkeypatch.setattr(workspace_root, "__file__", str(script))
    monkeypatch.chdir(script.parent)
    assert workspace_root._workspace_root() == workspace


def test_missing_workspace_is_not_replaced_by_the_dispatch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "scripts/tools.py"
    script.parent.mkdir()
    monkeypatch.setattr(workspace_root, "__file__", str(script))
    monkeypatch.chdir(script.parent)
    with pytest.raises(ValueError, match="no sandbox workspace"):
        workspace_root._workspace_root()


@pytest.mark.parametrize("filename", ["/workspace/example.py", "/workspace"])
def test_docker_filename_maps_to_only_this_subprocess_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> None:
    script = tmp_path / "sandbox/tmp/skill/scripts/tools.py"
    workspace = tmp_path / "sandbox/workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(workspace_root, "__file__", str(script))
    mapped = Path(workspace_root._workspace_argument(filename))
    assert mapped.is_relative_to(workspace)
    assert workspace_root._workspace_argument("return '/workspace/example.py'") == (
        "return '/workspace/example.py'"
    )


def test_docker_filename_cannot_escape_the_subprocess_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "sandbox/tmp/skill/scripts/tools.py"
    (tmp_path / "sandbox/workspace").mkdir(parents=True)
    monkeypatch.setattr(workspace_root, "__file__", str(script))
    with pytest.raises(ValueError, match="escapes"):
        workspace_root._workspace_argument("/workspace/../evaluator_task.jsonl")
