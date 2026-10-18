import hashlib
import json
import re
import shlex
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from defusedxml import ElementTree
from unidiff import PatchSet

from gemma4_agent.data_pipeline.junit import parse_junit
from gemma4_agent.trajectories.contracts import digest, write_json
from gemma4_agent.trajectories.sandbox import NativeSandbox
from gemma4_agent.trajectories.verifier import accepted_tests, production_patch


def _text_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _patch_wires(
    paths: Mapping[str, Path],
    profile: Literal["exact_v1", "git_apply_terminal_lf_v1"],
) -> tuple[dict[str, Path], dict[Path, dict[str, Any]]]:
    if profile not in {"exact_v1", "git_apply_terminal_lf_v1"}:
        raise ValueError("Unknown private patch wire profile")
    applied_paths = {}
    records = {}
    for name, original in paths.items():
        raw = original.read_bytes()
        added_lf = profile == "git_apply_terminal_lf_v1" and not raw.endswith(b"\n")
        applied_bytes = raw + b"\n" if added_lf else raw
        applied = original
        if profile == "git_apply_terminal_lf_v1":
            applied = original.with_name(name + ".applied-wire.diff")
            applied.write_bytes(applied_bytes)
        applied_paths[name] = applied
        records[applied] = {
            "profile": profile,
            "original_path": str(original),
            "original_sha256": digest(original),
            "original_bytes": len(raw),
            "applied_path": str(applied),
            "applied_sha256": digest(applied),
            "applied_bytes": len(applied_bytes),
            "terminal_lf_added": added_lf,
            "declared_framing": "append_one_terminal_lf_if_absent"
            if profile == "git_apply_terminal_lf_v1"
            else "exact_original_bytes",
        }
    return applied_paths, records


def _test_paths(patch: str) -> set[str]:
    files = PatchSet(patch)
    if not files:
        raise ValueError("Private test patch must be nonempty")
    paths = set()
    for file in files:
        path = PurePosixPath(file.path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or ".git" in path.parts
            or file.is_binary_file
            or not (
                "tests" in path.parts
                or "test" in path.parts
                or path.name.startswith("test_")
                or path.name.endswith("_test.py")
            )
        ):
            raise ValueError("Private test patch changes a non-test or unsafe path: " + file.path)
        paths.add(file.path)
    return paths


def _require_production(patch: str, protected: set[str]) -> None:
    production_patch(patch, protected)
    for file in PatchSet(patch):
        path = PurePosixPath(file.path)
        if (
            ".github" in path.parts
            or file.is_rename
            or path.suffix.lower() in {".toml", ".ini", ".cfg", ".yaml", ".yml", ".json", ".lock"}
            or path.name.lower().startswith(("requirements", "constraints"))
            or path.name in {"Pipfile", "Makefile", "Dockerfile", "noxfile.py"}
        ):
            raise ValueError("Production patch changes protected configuration: " + file.path)


def _assertion_failures(junit: Path) -> set[str]:
    failures = set()
    for case in ElementTree.parse(junit).iter("testcase"):
        failure = case.find("failure")
        if failure is None:
            continue
        details = "\n".join(
            [failure.get("type", ""), failure.get("message", ""), failure.text or ""]
        )
        if re.search(r"\bAssertionError\b|(?:^|\n)\s*(?:E\s+)?assert\s", details):
            failures.add(
                "::".join((case.get("file", ""), case.get("classname", ""), case.get("name", "")))
            )
    return failures


def _run_stage(
    sandbox: NativeSandbox,
    image: str,
    snapshot: Path,
    task: Mapping[str, Any],
    stage: str,
    patches: Sequence[Path],
    directory: Path,
    command: str,
    prepare_commands: list[list[str]],
    timeout_seconds: int,
    patch_wire_records: Mapping[Path, Mapping[str, Any]],
) -> dict[str, Any]:
    directory.mkdir(exist_ok=False)
    record: dict[str, Any] = {
        "stage": stage,
        "tests": {},
        "assertion_failures": [],
        "exit_code": None,
        "command": command,
        "patch_applications": [],
        "container": None,
        "cleanup_completed": False,
    }
    started = time.monotonic()
    container = None
    try:
        container = sandbox.start(image, snapshot, task["base_commit"], str(directory))
        record["container"] = container
        sandbox.prepare(container, deepcopy(prepare_commands))
        record["preparation_completed"] = True
        for index, patch in enumerate(patches):
            target = f"/tmp/codex-private-patch-{index}.diff"
            sandbox.copy_to(container, patch, target, bootstrap=True)
            apply_command = (
                "git apply --check " + shlex.quote(target) + " && git apply " + shlex.quote(target)
            )
            applied = sandbox.exec(container, apply_command, timeout=timeout_seconds)
            application = {
                "patch_sha256": digest(patch),
                "patch_wire": deepcopy(dict(patch_wire_records[patch])),
                "command": apply_command,
                "exit_code": applied.exit_code,
                "stdout": applied.stdout,
                "stderr": applied.stderr,
                "timed_out": applied.timed_out,
            }
            record["patch_applications"].append(application)
            write_json(directory / f"patch-{index}.json", application)
            if applied.exit_code or applied.timed_out:
                raise ValueError("Private verification patch application failed")
        result = sandbox.exec(container, command, timeout=timeout_seconds)
        record.update({"exit_code": result.exit_code, "timed_out": result.timed_out})
        (directory / "stdout.log").write_text(result.stdout)
        (directory / "stderr.log").write_text(result.stderr)
        junit = directory / "junit.xml"
        sandbox.copy_from(container, "/tmp/codex-private-junit.xml", junit)
        record["junit_sha256"] = digest(junit)
        record["tests"] = parse_junit(junit)
        record["assertion_failures"] = sorted(_assertion_failures(junit))
    except Exception as error:
        record["technical_error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if container is not None:
            try:
                sandbox.stop(container)
                record["cleanup_completed"] = True
            except Exception as error:
                record["cleanup_error"] = {"type": type(error).__name__, "message": str(error)}
        record["wall_s"] = time.monotonic() - started
        write_json(directory / "result.json", record)
    return record


def _health(base: dict[str, Any], gold: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    reasons = []
    for row in (base, gold):
        if row.get("technical_error") or row.get("cleanup_error") or row.get("timed_out"):
            reasons.append(row["stage"] + "_technical_failure")
        if not row["tests"]:
            reasons.append(row["stage"] + "_empty_tests")
        if "error" in row["tests"].values():
            reasons.append(row["stage"] + "_collection_or_environment_error")
    if base["exit_code"] != 1:
        reasons.append("base_not_functional_pytest_failure")
    failed = {key for key, status in base["tests"].items() if status == "fail"}
    assertions = set(base["assertion_failures"])
    if failed - assertions:
        reasons.append("base_non_assertion_failure")
    required_f2p = sorted(key for key in failed & assertions if gold["tests"].get(key) == "pass")
    required_p2p = sorted(
        key
        for key, status in base["tests"].items()
        if status == "pass" and gold["tests"].get(key) == "pass"
    )
    if not required_f2p:
        reasons.append("no_assertion_fail_to_pass")
    if set(base["tests"]) - set(gold["tests"]):
        reasons.append("test_disappeared_after_gold")
    if any(
        status == "pass" and gold["tests"].get(key) != "pass"
        for key, status in base["tests"].items()
    ):
        reasons.append("baseline_pass_to_pass_regression")
    original = {
        "required_f2p": required_f2p,
        "required_p2p": required_p2p,
        "stages": [base, gold],
    }
    _, gold_reasons = accepted_tests(gold["tests"], gold["exit_code"], original)
    reasons.extend("gold_" + reason for reason in gold_reasons)
    return original, sorted(set(reasons))


def verify_codex_candidate(
    sandbox: NativeSandbox,
    *,
    image: str,
    snapshot: Path,
    snapshot_sha256: str,
    public_task: Mapping[str, Any],
    candidate_patch: str,
    gold_patch: str,
    test_patch: str,
    pytest_args: Sequence[str],
    prepare_commands: Sequence[Sequence[str]],
    directory: Path,
    protected_paths: set[str] | None = None,
    profile: Mapping[str, Any] | None = None,
    timeout_seconds: int = 120,
    patch_wire_profile: Literal["exact_v1", "git_apply_terminal_lf_v1"] = "exact_v1",
) -> dict[str, Any]:
    """Produce private native evidence without granting semantic or training qualification."""
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result: dict[str, Any] = {
        "schema_version": "codex_private_native_verification_v1",
        "native_passed": False,
        "health_passed": False,
        "accepted": False,
        "training_qualified": False,
        "semantic_truth_verified": False,
        "private_evaluator_evidence_only": True,
        "patch_wire_profile": patch_wire_profile,
        "planned_stages": ["base", "gold", "candidate_0", "candidate_1"],
        "stages": [],
        "reasons": [],
    }
    try:
        paths = {}
        for name, patch in (
            ("gold", gold_patch),
            ("test", test_patch),
            ("candidate", candidate_patch),
        ):
            paths[name] = directory / (name + ".diff")
            paths[name].write_bytes(patch.encode("utf-8"))
        submitted = {
            "image": image,
            "snapshot": str(snapshot),
            "snapshot_sha256": snapshot_sha256,
            "public_task": deepcopy(dict(public_task)),
            "patch_sha256": {name: digest(path) for name, path in paths.items()},
            "pytest_args": list(pytest_args),
            "prepare_commands": [list(command) for command in prepare_commands],
            "timeout_seconds": timeout_seconds,
            "protected_paths": sorted(protected_paths or ()),
            "profile": deepcopy(dict(profile or {})),
            "patch_wire_profile": patch_wire_profile,
        }
        write_json(directory / "submitted-inputs.json", submitted)
        result["submitted_inputs_sha256"] = digest(directory / "submitted-inputs.json")
        applied_paths, patch_wire_records = _patch_wires(paths, patch_wire_profile)
        patch_wire_manifest = {
            name: patch_wire_records[path] for name, path in applied_paths.items()
        }
        write_json(directory / "patch-wire.json", patch_wire_manifest)
        result["patch_wire_sha256"] = digest(directory / "patch-wire.json")
        if re.fullmatch(r"(?:sha256:|.+@sha256:)[0-9a-f]{64}", image) is None:
            raise ValueError("Native verification requires an immutable image digest")
        if digest(snapshot) != snapshot_sha256:
            raise ValueError("Pinned base snapshot hash changed")
        if not 1 <= timeout_seconds <= 3600:
            raise ValueError("A finite native command timeout is required")
        if any(key in public_task for key in ("patch", "test_patch", "hints_text", "gold_patch")):
            raise ValueError("Public task contains private evaluator fields")
        task = {
            key: public_task[key]
            for key in ("instance_id", "repo", "base_commit", "problem_statement")
        }
        args = list(pytest_args)
        preparation = [list(command) for command in prepare_commands]
        if not args or any(not isinstance(arg, str) or not arg for arg in args):
            raise ValueError("A nonempty frozen pytest argument list is required")
        if any(arg.startswith(("--junitxml", "--junit-xml")) for arg in args):
            raise ValueError("JUnit output is owned by the private verifier")
        if any(
            not command or any(not isinstance(arg, str) or not arg for arg in command)
            for command in preparation
        ):
            raise ValueError("Preparation commands must contain explicit string arguments")
        protected = set(protected_paths or ()) | _test_paths(test_patch)
        _require_production(gold_patch, protected)
        _require_production(candidate_patch, protected)
        command = shlex.join(
            [
                "python",
                "-m",
                "pytest",
                *args,
                "-q",
                "-o",
                "junit_family=legacy",
                "--junitxml=/tmp/codex-private-junit.xml",
            ]
        )
        inputs = {
            "image": image,
            "snapshot": str(snapshot),
            "snapshot_sha256": snapshot_sha256,
            "public_task": task,
            "patch_sha256": {name: digest(path) for name, path in paths.items()},
            "pytest_args": args,
            "pytest_command": command,
            "pytest_command_sha256": _text_digest(command),
            "prepare_commands": preparation,
            "timeout_seconds": timeout_seconds,
            "protected_paths": sorted(protected),
            "profile": deepcopy(dict(profile or {})),
            "profile_sha256": _text_digest(json.dumps(dict(profile or {}), sort_keys=True)),
            "sandbox_preparation_profile": getattr(sandbox, "preparation_profile", None),
            "implementation_sha256": digest(Path(__file__)),
            "patch_wire_profile": patch_wire_profile,
            "patch_wire": patch_wire_manifest,
        }
        write_json(directory / "inputs.json", inputs)
        result["inputs_sha256"] = digest(directory / "inputs.json")
        for stage, patches in (
            ("base", [applied_paths["test"]]),
            ("gold", [applied_paths["gold"], applied_paths["test"]]),
        ):
            row = _run_stage(
                sandbox,
                image,
                snapshot,
                task,
                stage,
                patches,
                directory / stage,
                command,
                preparation,
                timeout_seconds,
                patch_wire_records,
            )
            result["stages"].append(row)
            if row.get("cleanup_error"):
                raise ValueError("Native container cleanup failed; later stages remain unstarted")
        original, reasons = _health(*result["stages"])
        result.update(
            {
                "required_f2p": original["required_f2p"],
                "required_p2p": original["required_p2p"],
                "health_passed": not reasons,
                "reasons": reasons,
            }
        )
        if not reasons:
            for repeat in range(2):
                stage = f"candidate_{repeat}"
                row = _run_stage(
                    sandbox,
                    image,
                    snapshot,
                    task,
                    stage,
                    [applied_paths["candidate"], applied_paths["test"]],
                    directory / stage,
                    command,
                    preparation,
                    timeout_seconds,
                    patch_wire_records,
                )
                passed, candidate_reasons = accepted_tests(row["tests"], row["exit_code"], original)
                if row.get("technical_error") or row.get("cleanup_error") or row.get("timed_out"):
                    candidate_reasons.append("technical_failure")
                row.update(
                    {"passed": passed and not candidate_reasons, "reasons": candidate_reasons}
                )
                write_json(directory / stage / "result.json", row)
                result["stages"].append(row)
                if row.get("cleanup_error"):
                    raise ValueError(
                        "Native container cleanup failed; later stages remain unstarted"
                    )
            repeats = result["stages"][2:]
            stable = repeats[0]["tests"] == repeats[1]["tests"]
            result["candidate_tests_stable"] = stable
            result["native_passed"] = all(row["passed"] for row in repeats) and stable
            if any(not row["passed"] for row in repeats):
                result["reasons"].append("candidate_repeats_not_clean")
            if not stable:
                result["reasons"].append("candidate_repeats_differ")
    except Exception as error:
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        result["reasons"].append("verification_incomplete_or_invalid")
    finally:
        result["unstarted_stages"] = [
            stage
            for stage in result["planned_stages"]
            if stage not in {row["stage"] for row in result["stages"]}
        ]
        result["wall_s"] = time.monotonic() - started
        write_json(directory / "result.json", result)
    return result
