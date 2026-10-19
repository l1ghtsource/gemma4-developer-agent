import json
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element, SubElement, tostring

import pytest

from gemma4_agent.trajectories import codex_native_verification as native_verifier
from gemma4_agent.trajectories.codex_native_verification import verify_codex_candidate
from gemma4_agent.trajectories.contracts import digest
from gemma4_agent.trajectories.sandbox import CommandResult, NativeSandbox

IMAGE = "sha256:" + "a" * 64
PRODUCTION = "--- a/pkg.py\n+++ b/pkg.py\n@@ -1 +1 @@\n-old = 1\n+old = 2\n"
TEST_PATCH = "--- a/tests/test_api.py\n+++ b/tests/test_api.py\n@@ -1 +1 @@\n-assert old == 1\n+assert old == 2\n"
TARGET = "tests/test_api.py::api::test_target"
EXISTING = "tests/test_api.py::api::test_existing"


def junit(statuses: dict[str, str]) -> str:
    suite = Element("testsuite", tests=str(len(statuses)))
    for name, status in statuses.items():
        case = SubElement(suite, "testcase", file="tests/test_api.py", classname="api", name=name)
        if status == "fail":
            SubElement(case, "failure", type="AssertionError", message="assert old == 2")
        elif status == "import":
            SubElement(
                case, "failure", type="ImportError", message="ImportError: missing dependency"
            )
        elif status == "error":
            SubElement(case, "error", message="collection failed")
        elif status == "non_assertion":
            SubElement(case, "failure", type="TypeError", message="unexpected argument")
        elif status == "skip":
            SubElement(case, "skipped", message="skipped")
    return tostring(suite, encoding="unicode")


class FakeSandbox(NativeSandbox):
    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.stopped: list[str] = []
        self.commands: list[tuple[str, str, int | None]] = []
        self.prepared: list[list[list[str]]] = []
        self.patches: dict[str, list[bytes]] = {}
        self.results = {
            "base": (1, junit({"test_target": "fail", "test_existing": "pass"})),
            "gold": (0, junit({"test_target": "pass", "test_existing": "pass"})),
            "candidate_0": (0, junit({"test_target": "pass", "test_existing": "pass"})),
            "candidate_1": (0, junit({"test_target": "pass", "test_existing": "pass"})),
        }
        self.failed_apply: set[str] = set()
        self.missing_junit: set[str] = set()
        self.failed_cleanup: set[str] = set()

    def start(self, image: str, snapshot: Path, base: str, identity: str) -> str:
        stage = Path(identity).name
        self.started.append({"image": image, "snapshot": snapshot, "base": base, "stage": stage})
        self.patches[stage] = []
        return stage

    def prepare(self, container: str, commands: list[list[str]]) -> None:
        self.prepared.append(commands)

    def copy_to(
        self, container: str, source: Path | str, target: str, *, bootstrap: bool = False
    ) -> None:
        assert bootstrap is True
        self.patches[container].append(Path(source).read_bytes())

    def exec(self, container: str, command: str, *, timeout: int | None = None) -> CommandResult:
        self.commands.append((container, command, timeout))
        if command.startswith("git apply"):
            return CommandResult(1 if container in self.failed_apply else 0, "apply log", "")
        return CommandResult(self.results[container][0], "pytest stdout", "pytest stderr")

    def copy_from(self, container: str, source: str, target: Path | str) -> None:
        if container in self.missing_junit:
            raise OSError("No JUnit file")
        Path(target).write_text(self.results[container][1])

    def stop(self, container: str) -> None:
        self.stopped.append(container)
        if container in self.failed_cleanup:
            raise RuntimeError("Cleanup failed")


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Any]:
    snapshot = tmp_path / "base.tgz"
    snapshot.write_bytes(b"synthetic snapshot; never executed")
    return {
        "image": IMAGE,
        "snapshot": snapshot,
        "snapshot_sha256": digest(snapshot),
        "public_task": {
            "instance_id": "synthetic-dev-task",
            "repo": "example/repo",
            "base_commit": "b" * 40,
            "problem_statement": "Synthetic verification control",
        },
        "candidate_patch": PRODUCTION,
        "gold_patch": PRODUCTION,
        "test_patch": TEST_PATCH,
        "pytest_args": ["tests/test_api.py"],
        "prepare_commands": [["python", "-m", "pip", "install", "--no-deps", "-e", "."]],
        "directory": tmp_path / "private-verification",
        "profile": {"profile_id": "synthetic-pinned-profile"},
    }


def test_native_verification_uses_four_fresh_stages_and_keeps_qualification_false(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is True
    assert result["health_passed"] is True
    assert result["required_f2p"] == [TARGET]
    assert result["required_p2p"] == [EXISTING]
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    assert result["semantic_truth_verified"] is False
    assert result["unstarted_stages"] == []
    assert [row["stage"] for row in sandbox.started] == [
        "base",
        "gold",
        "candidate_0",
        "candidate_1",
    ]
    assert sandbox.stopped == ["base", "gold", "candidate_0", "candidate_1"]
    assert sandbox.patches["base"] == [TEST_PATCH.encode()]
    assert sandbox.patches["gold"] == [PRODUCTION.encode(), TEST_PATCH.encode()]
    assert sandbox.patches["candidate_0"] == [PRODUCTION.encode(), TEST_PATCH.encode()]
    commands = [
        command for _, command, _ in sandbox.commands if not command.startswith("git apply")
    ]
    assert len(set(commands)) == 1
    assert len(commands) == 4
    assert sandbox.prepared == [inputs["prepare_commands"]] * 4
    assert all(row["image"] == IMAGE for row in sandbox.started)
    directory = inputs["directory"]
    assert (directory / "gold.diff").read_bytes() == PRODUCTION.encode()
    assert (directory / "base" / "stdout.log").read_text() == "pytest stdout"
    assert (directory / "candidate_1" / "junit.xml").exists()
    frozen = json.loads((directory / "inputs.json").read_text())
    assert frozen["pytest_command"] == commands[0]
    assert frozen["snapshot_sha256"] == inputs["snapshot_sha256"]


@pytest.mark.parametrize(
    ("stage", "statuses", "exit_code", "reason"),
    [
        (
            "base",
            {"test_target": "import", "test_existing": "pass"},
            1,
            "base_collection_or_environment_error",
        ),
        (
            "base",
            {"test_target": "error", "test_existing": "pass"},
            2,
            "base_collection_or_environment_error",
        ),
        (
            "base",
            {"test_target": "non_assertion", "test_existing": "pass"},
            1,
            "base_non_assertion_failure",
        ),
        ("base", {"test_target": "pass", "test_existing": "pass"}, 0, "no_assertion_fail_to_pass"),
        ("gold", {"test_target": "fail", "test_existing": "pass"}, 1, "gold_suite_not_clean"),
        ("gold", {"test_target": "pass", "test_existing": "skip"}, 0, "gold_new_skip"),
        ("gold", {"test_target": "pass"}, 0, "test_disappeared_after_gold"),
    ],
)
def test_unhealthy_private_controls_never_start_candidate(
    inputs: dict[str, Any], stage: str, statuses: dict[str, str], exit_code: int, reason: str
) -> None:
    sandbox = FakeSandbox()
    sandbox.results[stage] = (exit_code, junit(statuses))
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["health_passed"] is False
    assert result["native_passed"] is False
    assert reason in result["reasons"]
    assert [row["stage"] for row in sandbox.started] == ["base", "gold"]
    assert result["unstarted_stages"] == ["candidate_0", "candidate_1"]


@pytest.mark.parametrize("stage", ["base", "gold"])
def test_empty_or_missing_junit_is_retained_as_technical_failure(
    inputs: dict[str, Any], stage: str
) -> None:
    sandbox = FakeSandbox()
    sandbox.missing_junit.add(stage)
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    row = next(row for row in result["stages"] if row["stage"] == stage)
    assert row["technical_error"]["type"] == "OSError"
    assert (inputs["directory"] / stage / "stdout.log").exists()
    assert sandbox.stopped == ["base", "gold"]


def test_application_failure_is_preserved_without_running_that_suite(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    sandbox.failed_apply.add("base")
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert result["stages"][0]["patch_applications"][0]["exit_code"] == 1
    assert not any(
        stage == "base" and "-m pytest" in command for stage, command, _ in sandbox.commands
    )
    assert (inputs["directory"] / "base" / "patch-0.json").exists()


@pytest.mark.parametrize(
    "invalid_junit",
    [
        '<testsuite tests="0"/>',
        '<testsuite tests="2"><testcase name="duplicate"/><testcase name="duplicate"/></testsuite>',
        '<testsuite tests="2"><testcase name="only_one"/></testsuite>',
    ],
)
def test_invalid_junit_cannot_create_a_functional_health_label(
    inputs: dict[str, Any], invalid_junit: str
) -> None:
    sandbox = FakeSandbox()
    sandbox.results["base"] = (1, invalid_junit)
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert result["stages"][0]["technical_error"]["type"] == "ValueError"
    assert len(sandbox.started) == 2
    assert (inputs["directory"] / "base" / "junit.xml").read_text() == invalid_junit


def test_existing_base_skip_is_preserved_without_waiving_required_behavior(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    for stage, (exit_code, _) in sandbox.results.items():
        statuses = {
            "test_target": "fail" if stage == "base" else "pass",
            "test_existing": "pass",
            "test_optional": "skip",
        }
        sandbox.results[stage] = (exit_code, junit(statuses))
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is True
    assert result["required_f2p"] == [TARGET]
    assert result["required_p2p"] == [EXISTING]


@pytest.mark.parametrize("status", ["fail", "skip", "error"])
def test_both_candidate_repeats_execute_and_failed_result_cannot_pass(
    inputs: dict[str, Any], status: str
) -> None:
    sandbox = FakeSandbox()
    sandbox.results["candidate_0"] = (1, junit({"test_target": status, "test_existing": "pass"}))
    result = verify_codex_candidate(sandbox, **inputs)
    assert len(sandbox.started) == 4
    assert result["health_passed"] is True
    assert result["native_passed"] is False
    assert result["stages"][2]["passed"] is False
    assert result["stages"][3]["passed"] is True


def test_candidate_repeat_test_disappearance_refuses_even_clean_exit(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    sandbox.results["candidate_1"] = (0, junit({"test_target": "pass"}))
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert result["candidate_tests_stable"] is False
    assert "test_disappeared" in result["stages"][3]["reasons"]


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_private.py",
        "pkg/test_private.py",
        "pyproject.toml",
        "requirements.txt",
        ".github/workflows/test.yml",
        "pkg/settings.json",
    ],
)
def test_protected_candidate_never_reaches_native_execution(
    inputs: dict[str, Any], path: str
) -> None:
    sandbox = FakeSandbox()
    inputs["candidate_patch"] = PRODUCTION.replace("pkg.py", path)
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert sandbox.started == []
    assert (inputs["directory"] / "candidate.diff").read_text() == inputs["candidate_patch"]
    assert "submitted_inputs_sha256" in result


@pytest.mark.parametrize("change", ["image", "snapshot", "private_fields", "junit_argument"])
def test_pinned_inputs_refuse_before_execution(inputs: dict[str, Any], change: str) -> None:
    sandbox = FakeSandbox()
    if change == "image":
        inputs["image"] = "mutable:tag"
    elif change == "snapshot":
        inputs["snapshot_sha256"] = "0" * 64
    elif change == "private_fields":
        inputs["public_task"]["test_patch"] = "must stay private"
    else:
        inputs["pytest_args"].append("--junitxml=override.xml")
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert sandbox.started == []
    assert result["error"]["type"] == "ValueError"


def test_cleanup_failure_stops_future_stages_without_retry(inputs: dict[str, Any]) -> None:
    sandbox = FakeSandbox()
    sandbox.failed_cleanup.add("base")
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert len(sandbox.started) == 1
    assert result["stages"][0]["cleanup_error"]["message"] == "Cleanup failed"
    assert result["unstarted_stages"] == ["gold", "candidate_0", "candidate_1"]


def test_same_output_directory_cannot_resume(inputs: dict[str, Any]) -> None:
    sandbox = FakeSandbox()
    verify_codex_candidate(sandbox, **inputs)
    with pytest.raises(FileExistsError):
        verify_codex_candidate(sandbox, **inputs)
    assert len(sandbox.started) == 4


def test_default_wire_profile_applies_exact_original_bytes_without_terminal_lf(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    for name in ("gold_patch", "test_patch", "candidate_patch"):
        inputs[name] = inputs[name].removesuffix("\n")
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["patch_wire_profile"] == "exact_v1"
    assert sandbox.patches["base"] == [inputs["test_patch"].encode()]
    assert sandbox.patches["gold"] == [
        inputs["gold_patch"].encode(),
        inputs["test_patch"].encode(),
    ]
    directory = inputs["directory"]
    assert list(directory.glob("*.applied-wire.diff")) == []
    manifest = json.loads((directory / "patch-wire.json").read_text())
    assert all(row["terminal_lf_added"] is False for row in manifest.values())
    assert all(row["original_sha256"] == row["applied_sha256"] for row in manifest.values())


@pytest.mark.parametrize(
    ("line_ending", "has_terminal_lf"),
    [("\n", False), ("\n", True), ("\r\n", False), ("\r\n", True)],
)
def test_optional_wire_profile_only_appends_absent_terminal_lf_and_keeps_raw_bytes(
    inputs: dict[str, Any], line_ending: str, has_terminal_lf: bool
) -> None:
    sandbox = FakeSandbox()
    for name in ("gold_patch", "test_patch", "candidate_patch"):
        patch = inputs[name].replace("\n", line_ending)
        inputs[name] = patch if has_terminal_lf else patch.removesuffix("\n")
    result = verify_codex_candidate(
        sandbox, **inputs, patch_wire_profile="git_apply_terminal_lf_v1"
    )
    assert result["native_passed"] is True
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    directory = inputs["directory"]
    manifest = json.loads((directory / "patch-wire.json").read_text())
    for name in ("gold", "test", "candidate"):
        original = inputs[name + "_patch"].encode()
        expected = original if has_terminal_lf else original + b"\n"
        assert (directory / (name + ".diff")).read_bytes() == original
        assert (directory / (name + ".applied-wire.diff")).read_bytes() == expected
        record = manifest[name]
        assert record["original_sha256"] == digest(directory / (name + ".diff"))
        assert record["applied_sha256"] == digest(directory / (name + ".applied-wire.diff"))
        assert record["original_bytes"] == len(original)
        assert record["applied_bytes"] == len(expected)
        assert record["terminal_lf_added"] is not has_terminal_lf
        assert record["declared_framing"] == "append_one_terminal_lf_if_absent"
    expected_test = inputs["test_patch"].encode() + (b"" if has_terminal_lf else b"\n")
    assert sandbox.patches["base"] == [expected_test]
    base_application = result["stages"][0]["patch_applications"][0]
    assert base_application["patch_wire"] == manifest["test"]
    assert base_application["patch_sha256"] == manifest["test"]["applied_sha256"]
    frozen = json.loads((directory / "inputs.json").read_text())
    assert frozen["patch_wire_profile"] == "git_apply_terminal_lf_v1"
    assert frozen["patch_wire"] == manifest


def test_optional_wire_profile_preserves_no_final_newline_marker(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    marker = "\\ No newline at end of file"
    inputs["candidate_patch"] = PRODUCTION + marker
    result = verify_codex_candidate(
        sandbox, **inputs, patch_wire_profile="git_apply_terminal_lf_v1"
    )
    assert result["native_passed"] is True
    raw = inputs["candidate_patch"].encode()
    assert (inputs["directory"] / "candidate.diff").read_bytes() == raw
    assert sandbox.patches["candidate_0"][0] == raw + b"\n"
    assert (
        (inputs["directory"] / "candidate.applied-wire.diff")
        .read_bytes()
        .endswith(marker.encode() + b"\n")
    )


def test_optional_wire_profile_does_not_repair_truncated_hunk(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    inputs["candidate_patch"] = PRODUCTION.replace("@@ -1 +1 @@", "@@ -1,2 +1,2 @@").rstrip("\n")
    result = verify_codex_candidate(
        sandbox, **inputs, patch_wire_profile="git_apply_terminal_lf_v1"
    )
    assert result["native_passed"] is False
    assert sandbox.started == []
    assert result["error"]["type"] == "UnidiffParseError"
    raw = inputs["candidate_patch"].encode()
    assert (inputs["directory"] / "candidate.diff").read_bytes() == raw
    assert (inputs["directory"] / "candidate.applied-wire.diff").read_bytes() == raw + b"\n"


def test_optional_wire_profile_preserves_actual_git_application_failure(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    sandbox.failed_apply.add("base")
    inputs["test_patch"] = TEST_PATCH.removesuffix("\n")
    result = verify_codex_candidate(
        sandbox, **inputs, patch_wire_profile="git_apply_terminal_lf_v1"
    )
    assert result["native_passed"] is False
    application = result["stages"][0]["patch_applications"][0]
    assert application["exit_code"] == 1
    assert application["patch_wire"]["terminal_lf_added"] is True
    assert not any(
        stage == "base" and "-m pytest" in command for stage, command, _ in sandbox.commands
    )
    assert (inputs["directory"] / "test.diff").read_bytes() == inputs["test_patch"].encode()


def test_unknown_wire_profile_refuses_before_native_execution(inputs: dict[str, Any]) -> None:
    sandbox = FakeSandbox()
    inputs["patch_wire_profile"] = "unknown"
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["native_passed"] is False
    assert sandbox.started == []
    assert result["error"]["message"] == "Unknown private patch wire profile"
    assert (inputs["directory"] / "candidate.diff").read_bytes() == PRODUCTION.encode()


@pytest.mark.parametrize("exception", ["TypeError", "AttributeError", "IndexError", "ValueError"])
def test_optional_health_accepts_reached_test_exception_fixed_by_gold(
    inputs: dict[str, Any], exception: str
) -> None:
    sandbox = FakeSandbox()
    xml = junit({"test_target": "non_assertion", "test_existing": "pass"}).replace(
        'type="TypeError"', f'type="{exception}"'
    )
    sandbox.results["base"] = (1, xml)
    result = verify_codex_candidate(sandbox, **inputs, health_profile="test_call_failures_v1")
    assert result["health_passed"] is True
    assert result["native_passed"] is True
    assert result["required_f2p"] == [TARGET]
    assert result["required_p2p"] == [EXISTING]
    assert result["stages"][0]["assertion_failures"] == []
    assert result["stages"][0]["test_call_failures"] == [TARGET]
    assert result["accepted"] is False
    assert result["training_qualified"] is False
    frozen = json.loads((inputs["directory"] / "inputs.json").read_text())
    assert frozen["health_profile"] == "test_call_failures_v1"


@pytest.mark.parametrize(
    "exception",
    ["ImportError", "ModuleNotFoundError", "MemoryError", "SystemExit", "KeyboardInterrupt"],
)
def test_optional_health_still_refuses_infrastructure_and_process_failures(
    inputs: dict[str, Any], exception: str
) -> None:
    sandbox = FakeSandbox()
    xml = (
        junit({"test_target": "non_assertion", "test_existing": "pass"})
        .replace('type="TypeError"', f'type="{exception}"')
        .replace("unexpected argument", exception + ": failure")
    )
    sandbox.results["base"] = (1, xml)
    result = verify_codex_candidate(sandbox, **inputs, health_profile="test_call_failures_v1")
    assert result["health_passed"] is False
    assert result["unstarted_stages"] == ["candidate_0", "candidate_1"]
    assert result["stages"][0]["test_call_failures"] == []


@pytest.mark.parametrize("stage", ["base", "gold"])
def test_optional_health_refuses_junit_setup_or_collection_error(
    inputs: dict[str, Any], stage: str
) -> None:
    sandbox = FakeSandbox()
    sandbox.results[stage] = (1, junit({"test_target": "error", "test_existing": "pass"}))
    result = verify_codex_candidate(sandbox, **inputs, health_profile="test_call_failures_v1")
    assert result["health_passed"] is False
    assert stage + "_collection_or_environment_error" in result["reasons"]
    assert result["unstarted_stages"] == ["candidate_0", "candidate_1"]


def test_optional_health_preserves_real_candidate_failure(inputs: dict[str, Any]) -> None:
    sandbox = FakeSandbox()
    sandbox.results["base"] = (1, junit({"test_target": "non_assertion", "test_existing": "pass"}))
    sandbox.results["candidate_0"] = sandbox.results["base"]
    result = verify_codex_candidate(sandbox, **inputs, health_profile="test_call_failures_v1")
    assert result["health_passed"] is True
    assert result["native_passed"] is False
    assert result["stages"][2]["passed"] is False


def test_registered_test_body_timeout_is_a_failure_not_a_process_kill(
    inputs: dict[str, Any],
) -> None:
    sandbox = FakeSandbox()
    xml = (
        junit({"test_target": "non_assertion", "test_existing": "pass"})
        .replace('type="TypeError"', 'type="Failed"')
        .replace("unexpected argument", "Timeout (&gt;2.0s) from pytest-timeout.")
    )
    sandbox.results["base"] = (1, xml)
    result = verify_codex_candidate(sandbox, **inputs, health_profile="test_call_failures_v1")
    assert result["health_passed"] is True
    assert result["required_f2p"] == [TARGET]
    assert result["native_passed"] is True


def test_unknown_health_profile_refuses_before_execution(inputs: dict[str, Any]) -> None:
    sandbox = FakeSandbox()
    inputs["health_profile"] = "unknown"
    result = verify_codex_candidate(sandbox, **inputs)
    assert result["error"]["message"] == "Unknown private native health profile"
    assert sandbox.started == []


@pytest.mark.parametrize(
    ("exit_code", "oom_delta", "cause"),
    [
        (137, 1, "cgroup_oom_kill"),
        (137, 0, "sigkill_cause_unestablished"),
        (124, 0, "command_timeout"),
        (0, 0, "ordinary_exit"),
    ],
)
def test_termination_diagnosis_does_not_infer_timeout_from_sigkill(
    exit_code: int, oom_delta: int, cause: str
) -> None:
    before = {"state": {"OOMKilled": False}, "cgroup": {"memory.events": "oom_kill 3\n"}}
    after = {
        "state": {"OOMKilled": False},
        "cgroup": {"memory.events": f"oom_kill {3 + oom_delta}\n"},
    }
    result = native_verifier._termination_diagnosis(before, after, exit_code)
    assert result["cause"] == cause
    assert result["memory_event_delta"]["oom_kill"] == oom_delta


def test_optional_resources_survive_missing_junit_and_preserve_refusal(
    inputs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox = FakeSandbox()
    sandbox.results["base"] = (137, "")
    sandbox.missing_junit.add("base")
    calls = []

    def snapshot(_sandbox: NativeSandbox, container: str) -> dict[str, Any]:
        calls.append(container)
        return {
            "state": {"OOMKilled": False},
            "cgroup": {"memory.events": f"oom_kill {int(len(calls) == 2)}\n"},
        }

    monkeypatch.setattr(native_verifier, "_resource_snapshot", snapshot)
    result = verify_codex_candidate(sandbox, **inputs, collect_resources=True)
    assert result["health_passed"] is False
    assert result["stages"][0]["termination_diagnosis"]["cause"] == "cgroup_oom_kill"
    assert result["stages"][0]["technical_error"]["message"] == "No JUnit file"
    assert result["unstarted_stages"] == ["candidate_0", "candidate_1"]
    assert calls == ["base", "base", "gold", "gold"]
