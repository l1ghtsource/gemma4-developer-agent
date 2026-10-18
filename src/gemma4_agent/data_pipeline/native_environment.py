import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from gemma4_agent.data_pipeline.dependency_budget import (
    DependencyDeferred,
    check_dependency_budget,
    remaining_timeout,
)
from gemma4_agent.data_pipeline.dependency_errors import transient_dependency_failure
from gemma4_agent.data_pipeline.environment import EnvironmentPlan, infer_environment
from gemma4_agent.data_pipeline.models import Candidate, sha256, write_json
from gemma4_agent.data_pipeline.wheelhouse import prepare_wheelhouse


def supplemental_dependencies_hash(output: Path, task_ids: list[str]) -> str:
    inputs = []
    for task_id in sorted(task_ids):
        path = output / "extra-dependencies" / (task_id + ".json")
        runtime = output / "runtime-profiles" / (task_id + ".json")
        inputs.append(
            (
                task_id,
                sha256(path.read_bytes()) if path.exists() else None,
                sha256(runtime.read_bytes()) if runtime.exists() else None,
            )
        )
    return sha256(json.dumps(inputs))


def native_images(output: Path, default_image: str) -> list[dict[str, str]]:
    path = output / "native-python-images.json"
    if not path.exists():
        return [{"version": "3.12", "image": default_image}]
    images = json.loads(path.read_text())
    if not isinstance(images, list) or not images:
        raise ValueError("Native Python image profiles must be a nonempty list")
    for image in images:
        Version(image["version"])
        if "@sha256:" not in image["image"]:
            raise ValueError("Native Python image profiles must use pinned digests")
    return images


def native_debian_repository(output: Path, image: str, fallback: Path) -> Path:
    for profile in native_images(output, image):
        if profile["image"] == image:
            repository = Path(profile.get("debian_repository", str(fallback)))
            if not (repository / "Packages").is_file():
                raise ValueError("Native Debian repository has no package index")
            return repository
    raise ValueError("No system package profile matches the selected native image")


def conflicting_inferred_defaults(
    requirements: list[str], fallbacks: list[str], error: Exception
) -> dict[str, str]:
    message = " ".join(str(error).lower().split())
    if not any(marker in message for marker in ["no solution found", "unsatisfiable"]):
        return {}
    return {
        value: replacement
        for value, replacement in {
            "pytest>=7,<9": "pytest>=7",
            "setuptools<81": "setuptools",
        }.items()
        if value in fallbacks
        and value in requirements
        and Requirement(value).name.lower() in message
    }


def prepare_native_environment(
    snapshot: Path,
    candidate: Candidate,
    *,
    output: Path,
    default_image: str,
    proxy: str,
    extras: list[str],
    receipt: Path,
    progress_key: str | None = None,
) -> tuple[EnvironmentPlan, Path, list[str], str, str]:
    progress_path = output / "dependency-progress" / (candidate.task_id + ".json")
    progress = (
        json.loads(progress_path.read_text()) if progress_key and progress_path.exists() else {}
    )
    if progress.get("input_sha256") != progress_key:
        progress = {}
    images = native_images(output, default_image)
    start = next(
        (
            index
            for index, image in enumerate(images)
            if image["version"] == progress.get("version")
        ),
        0,
    )
    runtime_constraints = []
    packages = []
    for value in extras:
        requirement = Requirement(value)
        if requirement.name.lower() == "python" and not requirement.url and not requirement.marker:
            runtime_constraints.append(str(requirement.specifier))
        else:
            packages.append(value)
    failures: list[dict[str, Any]] = []
    for image in images[start:]:
        check_dependency_budget()
        version = image["version"]
        minor = ".".join(version.split(".")[:2])
        plan = infer_environment(
            snapshot,
            candidate,
            python_version=minor,
            metadata_cache=output / "snapshot-metadata" / (candidate.task_id + ".json"),
        )
        if any(
            not any(Version(version) in SpecifierSet(branch.strip()) for branch in spec.split("||"))
            for spec in [*plan.requires_python, *runtime_constraints]
        ):
            failures.append({"version": version, "reason": "outside_repository_requires_python"})
            continue
        first_plan = plan
        for branch in range(first_plan.dependency_branches):
            if image["version"] == progress.get("version") and branch < progress.get("branch", 0):
                continue
            check_dependency_budget()
            plan = (
                first_plan
                if branch == 0
                else infer_environment(
                    snapshot,
                    candidate,
                    python_version=minor,
                    dependency_branch=branch,
                    metadata_cache=output / "snapshot-metadata" / (candidate.task_id + ".json"),
                )
            )
            supplemental_names = {canonicalize_name(Requirement(value).name) for value in packages}
            overridden_fallbacks = {
                value
                for value in plan.fallback_requirements
                if canonicalize_name(Requirement(value).name) in supplemental_names
            }
            requirements = sorted(
                {value for value in plan.requirements if value not in overridden_fallbacks}
                | set(packages)
            )
            if progress_key:
                write_json(
                    progress_path,
                    {"input_sha256": progress_key, "version": version, "branch": branch},
                )
            try:
                retry = 0
                while True:
                    check_dependency_budget()
                    try:
                        wheels, pins = prepare_wheelhouse(
                            requirements,
                            output / "wheel-cache",
                            proxy,
                            source_builder_image=image["image"],
                            python_version=version,
                            glibc_minor=int(image.get("glibc_minor", "41")),
                            snapshot=snapshot,
                        )
                        break
                    except DependencyDeferred:
                        raise
                    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
                        check_dependency_budget()
                        adjustments = conflicting_inferred_defaults(
                            requirements, plan.fallback_requirements, error
                        )
                        if adjustments:
                            failures.append(
                                {
                                    "version": version,
                                    "branch": branch,
                                    "reason": str(error),
                                    "relaxed_inferred_defaults": adjustments,
                                }
                            )
                            requirements = sorted(
                                adjustments.get(value, value) for value in requirements
                            )
                            plan = replace(
                                plan,
                                requirements=[
                                    adjustments.get(value, value) for value in plan.requirements
                                ],
                                fallback_requirements=[
                                    adjustments.get(value, value)
                                    for value in plan.fallback_requirements
                                ],
                            )
                            write_json(
                                receipt, {"state": "retrying_dependencies", "attempts": failures}
                            )
                            continue
                        if not transient_dependency_failure(error) or retry == 2:
                            raise
                        failures.append(
                            {
                                "version": version,
                                "branch": branch,
                                "retry": retry + 1,
                                "reason": str(error),
                            }
                        )
                        write_json(
                            receipt, {"state": "retrying_dependencies", "attempts": failures}
                        )
                        time.sleep(remaining_timeout(retry + 1))
                        retry += 1
            except DependencyDeferred:
                raise
            except (RuntimeError, ValueError) as error:
                failures.append({"version": version, "branch": branch, "reason": str(error)})
                write_json(receipt, {"state": "unresolved", "attempts": failures})
                message = " ".join(str(error).lower().split())
                if not any(
                    marker in message
                    for marker in [
                        "no solution found",
                        "unsatisfiable",
                        "no python",
                        "no compatible wheel",
                    ]
                ):
                    raise
                continue
            write_json(
                receipt,
                {
                    "state": "dependencies_ready",
                    "python_version": version,
                    "python_image": image["image"],
                    "requirements": requirements,
                    "install": pins,
                    "wheelhouse": str(wheels),
                    "attempts": failures,
                    "dependency_branch": branch,
                    "runtime_constraints": runtime_constraints,
                },
            )
            return plan, wheels, pins, image["image"], version
    if progress_key:
        progress_path.unlink(missing_ok=True)
    raise ValueError(
        "No prepared native Python profile satisfies dependencies: " + json.dumps(failures)
    )
