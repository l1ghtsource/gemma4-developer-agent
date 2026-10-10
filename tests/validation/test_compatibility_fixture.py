import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.evaluation.compatibility_fixture import create_fixture


@pytest.mark.parametrize("public_default", [False, True])
def test_technical_fixture_has_clean_base_and_a_real_fail_to_pass(
    tmp_path: Path, public_default: bool
) -> None:
    data, iid = create_fixture(tmp_path / "fixture", public_default=public_default)
    row = json.loads((data / "tasks.jsonl").read_text())
    workspace = tmp_path / "replay"
    with tarfile.open(data / "snapshots" / (iid + ".tgz")) as archive:
        archive.extractall(workspace, filter="data")
    assert not (workspace / "test_compatibility.py").exists()
    assert ("value=1" if public_default else "return 1") in (
        workspace / "fixture_value.py"
    ).read_text()
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=workspace) == b""

    def apply(patch: str) -> None:
        subprocess.run(["git", "apply", "-"], input=patch, text=True, cwd=workspace, check=True)

    def verify() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "test_compatibility.py"],
            cwd=workspace,
            env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
        )

    apply(row["test_patch"])
    assert verify().returncode == 1
    apply(row["patch"])
    assert verify().returncode == 0
