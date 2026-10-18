import json
import shlex
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from unidiff import PatchSet

from gemma4_agent.data_pipeline.junit import parse_junit
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.sandbox import NativeSandbox


def read_patch(path: Path) -> str:
    """Decode a persisted patch without translating CRLF context or changing its bytes."""
    return path.read_bytes().decode("utf-8")


def production_patch(patch: str, protected: set[str]) -> None:
    files = PatchSet(patch)
    if not files:
        raise ValueError("Empty production patch")
    for file in files:
        path = Path(file.path)
        if (
            file.is_binary_file
            or path.is_absolute()
            or ".." in path.parts
            or file.path in protected
            or ".git" in path.parts
            or "tests" in path.parts
            or "test" in path.parts
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
            or path.name
            in {"pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini", "conftest.py"}
        ):
            raise ValueError("Patch changes a protected or non-production path: " + file.path)


def accepted_tests(
    tests: Mapping[str, str],
    exit_code: int,
    original: dict[str, Any],
) -> tuple[bool, list[str]]:
    reasons = []
    if exit_code != 0 or not tests or any(value in {"fail", "error"} for value in tests.values()):
        reasons.append("suite_not_clean")
    required = original["required_f2p"] + original["required_p2p"]
    if not required or any(tests.get(name) != "pass" for name in required):
        reasons.append("required_behavior_missing")
    base = next(row for row in original["stages"] if row["stage"] == "base")
    allowed_skips = {key for key, value in base["tests"].items() if value == "skip"}
    if any(value == "skip" and key not in allowed_skips for key, value in tests.items()):
        reasons.append("new_skip")
    gold = next(row for row in original["stages"] if row["stage"] == "gold")
    if set(gold["tests"]) - set(tests):
        reasons.append("test_disappeared")
    return not reasons, reasons


def verify(
    sandbox: NativeSandbox,
    image: str,
    snapshot: Path,
    task: dict[str, Any],
    evaluator: dict[str, Any],
    evidence: Path,
    patch: Path,
    directory: Path,
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    original = json.loads((evidence / "verification.json").read_text())
    candidate = json.loads((evidence / "candidate.json").read_text())
    profile = json.loads((evidence / "config.json").read_text())["repositories"][0]
    production_patch(read_patch(patch), set(candidate["test_paths"]))
    test_patch = directory / "test_patch.diff"
    test_patch.write_text(evaluator["test_patch"])
    repeats = []
    for repeat in range(2):
        container = sandbox.start(
            image, snapshot, task["base_commit"], str(directory) + str(repeat)
        )
        try:
            sandbox.prepare(container, profile.get("prepare_commands", []))
            sandbox.copy_to(container, patch, "/tmp/patch.diff", bootstrap=True)
            sandbox.copy_to(container, test_patch, "/tmp/test_patch.diff", bootstrap=True)
            applied = sandbox.exec(
                container,
                "git apply --check /tmp/patch.diff && git apply /tmp/patch.diff && git apply --check /tmp/test_patch.diff && git apply /tmp/test_patch.diff",
            )
            if applied.exit_code:
                raise ValueError("Independent patch application failed: " + applied.stderr)
            result = sandbox.exec(
                container,
                shlex.join(
                    [
                        "python",
                        "-m",
                        "pytest",
                        *profile["pytest_args"],
                        "-q",
                        "-o",
                        "junit_family=legacy",
                        "--junitxml=/tmp/junit.xml",
                    ]
                ),
                timeout=120,
            )
            (directory / f"run-{repeat}.log").write_text(result.stdout + result.stderr)
            junit = directory / f"junit-{repeat}.xml"
            try:
                sandbox.copy_from(container, "/tmp/junit.xml", junit)
                tests = parse_junit(junit)
            except (OSError, ValueError):
                tests = {}
            passed, reasons = accepted_tests(tests, result.exit_code, original)
            repeats.append(
                {
                    "passed": passed,
                    "reasons": reasons,
                    "tests": tests,
                    "exit_code": result.exit_code,
                }
            )
        finally:
            sandbox.stop(container)
    passed = all(row["passed"] for row in repeats) and repeats[0]["tests"] == repeats[1]["tests"]
    result = {
        "passed": passed,
        "repeats": repeats,
        "patch_sha256": digest(patch),
        "wall_s": time.monotonic() - started,
    }
    write_json(directory / "result.json", result)
    return result
