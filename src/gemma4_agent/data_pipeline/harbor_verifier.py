import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def run_verifier() -> bool:
    source = Path("/workspace")
    labels = json.loads(Path("/tests/labels.json").read_text())
    with tempfile.TemporaryDirectory() as temporary:
        workspace = Path(temporary) / "repo"
        # Reconstruct a clean base, preserving the proposed production change only.
        subprocess.run(
            ["git", "config", "--global", "--add", "safe.directory", str(source)], check=True
        )
        subprocess.run(["git", "add", "-N", "."], cwd=source, check=True)
        diff = subprocess.check_output(
            ["git", "diff", labels["base_commit"], "--binary"], cwd=source
        )
        changed = subprocess.check_output(
            ["git", "diff", labels["base_commit"], "--name-only"], cwd=source, text=True
        ).splitlines()
        if any(
            not path.endswith(".py")
            or Path(path).name
            in {"conftest.py", "setup.py", "noxfile.py", "sitecustomize.py", "usercustomize.py"}
            or {"test", "tests", "testing"} & set(Path(path).parts)
            or Path(path).name.startswith("test_")
            or Path(path).name.endswith("_test.py")
            for path in changed
        ):
            return False
        subprocess.run(
            ["git", "clone", "--quiet", "--no-hardlinks", str(source), str(workspace)], check=True
        )
        subprocess.run(
            ["git", "checkout", "--quiet", "--detach", labels["base_commit"]],
            cwd=workspace,
            check=True,
        )
        if diff:
            subprocess.run(["git", "apply", "-"], input=diff, cwd=workspace, check=True)
        for command in labels.get("prepare_commands", []):
            subprocess.run(command, cwd=workspace, check=True)
        subprocess.run(["git", "apply", "/tests/test_patch.diff"], cwd=workspace, check=True)
        junit = Path(temporary) / "junit.xml"
        result = subprocess.run(
            [
                "python",
                "-m",
                "pytest",
                *labels["pytest_args"],
                "-q",
                "-o",
                "junit_family=legacy",
                "-p",
                "no:cacheprovider",
                f"--junitxml={junit}",
            ],
            cwd=workspace,
            check=False,
            env={**os.environ, "PYTHONPATH": f"{workspace / 'src'}:{workspace}"},
        )
        if result.returncode or not junit.exists():
            return False
        passed = set()
        for case in ET.parse(junit).iter("testcase"):
            if any(case.find(tag) is not None for tag in ("failure", "error")):
                return False
            if case.find("skipped") is None:
                passed.add(
                    "::".join(
                        (case.get("file", ""), case.get("classname", ""), case.get("name", ""))
                    )
                )
        return bool(passed) and set(labels["required_f2p"] + labels["required_p2p"]) <= passed


if __name__ == "__main__":
    try:
        accepted = run_verifier()
    except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError):
        accepted = False
    reward = Path("/logs/verifier/reward.txt")
    reward.parent.mkdir(parents=True, exist_ok=True)
    reward.write_text("1.0\n" if accepted else "0.0\n")
