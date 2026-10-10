import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from gemma4_agent.evaluation.compatibility_fixture import create_fixture


@pytest.mark.parametrize(
    "profile", ["value", "public_default", "public_callers", "public_contracts"]
)
def test_technical_fixture_has_clean_base_and_a_real_fail_to_pass(
    tmp_path: Path, profile: str
) -> None:
    public_default = profile in {"public_default", "public_contracts"}
    public_callers = profile == "public_callers"
    data, iid = create_fixture(
        tmp_path / "fixture",
        public_default=profile == "public_default",
        public_callers=public_callers,
        public_contracts=profile == "public_contracts",
    )
    row = json.loads((data / "tasks.jsonl").read_text())
    workspace = tmp_path / "replay"
    with tarfile.open(data / "snapshots" / (iid + ".tgz")) as archive:
        archive.extractall(workspace, filter="data")
    assert not (workspace / "test_compatibility.py").exists()
    expected = "legacy=False" if public_callers else "value=1" if public_default else "return 1"
    assert expected in (workspace / "fixture_value.py").read_text()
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
    if public_callers:
        retained = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "test_compatibility.py::test_retained_public_caller",
            ],
            cwd=workspace,
            capture_output=True,
            text=True,
        )
        assert retained.returncode == 0
        helper = workspace / "fixture_value.py"
        helper.write_text("def answer(value):\n    return value\n")
        from gemma4_agent.harnesses.assets.caller_audit import audit_callers

        assert audit_callers(workspace)["findings"][0]["path"] == "fixture_caller.py"
        assert "TypeError" in verify().stdout
        subprocess.run(["git", "checkout", "--", "fixture_value.py"], cwd=workspace, check=True)
    apply(row["patch"])
    assert verify().returncode == 0


@pytest.mark.parametrize(
    "profiles",
    [
        {"public_default": True, "public_callers": True},
        {"public_default": True, "public_contracts": True},
        {"public_callers": True, "public_contracts": True},
    ],
)
def test_profiles_cannot_be_silently_combined(tmp_path: Path, profiles: dict[str, bool]) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        create_fixture(tmp_path / "fixture", **profiles)
    assert not (tmp_path / "fixture").exists()
