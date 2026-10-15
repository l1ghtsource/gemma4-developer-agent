import subprocess
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.sandbox import NativeSandbox
from gemma4_agent.trajectories.verifier import read_patch


def test_captured_git_diff_keeps_crlf_and_applies_to_clean_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run = subprocess.run

    def git(*arguments: str, **kwargs: Any):
        return real_run(
            ["git", *arguments], cwd=tmp_path, check=True, capture_output=True, **kwargs
        )

    git("init", "--quiet")
    git("config", "user.name", "Trajectory fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "core.autocrlf", "false")
    document = tmp_path / "document.md"
    document.write_bytes(b"first\r\nold\r\nlast\r\n")
    git("add", "document.md")
    git("commit", "--quiet", "-m", "base")
    document.write_bytes(b"first\r\nnew\r\nlast\r\n")

    def dispatch_container_output(_arguments: list[str], **kwargs: Any):
        return real_run(["git", "diff", "--binary"], cwd=tmp_path, **kwargs)

    monkeypatch.setattr(subprocess, "run", dispatch_container_output)
    sandbox = NativeSandbox("unix:///unused", "line-ending-fixture")
    result = sandbox.docker("exec", "fixture", "git", "diff", "--binary")
    assert isinstance(result.stdout, str)
    assert "\r\n" in result.stdout
    patch = tmp_path / "candidate.patch"
    patch.write_bytes(result.stdout.encode("utf-8"))
    assert read_patch(patch) == result.stdout
    persisted_replay = tmp_path / "replayed.patch"
    persisted_replay.write_text(read_patch(patch))
    assert persisted_replay.read_bytes() == patch.read_bytes()
    git("reset", "--hard", "--quiet", "HEAD")
    git("apply", "--check", str(persisted_replay))
    git("apply", str(persisted_replay))
    assert document.read_bytes() == b"first\r\nnew\r\nlast\r\n"
