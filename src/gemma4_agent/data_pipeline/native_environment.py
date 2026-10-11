import json
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet
from packaging.version import Version

from gemma4_agent.data_pipeline.environment import EnvironmentPlan, infer_environment
from gemma4_agent.data_pipeline.models import Candidate, write_json
from gemma4_agent.data_pipeline.wheelhouse import prepare_wheelhouse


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


def prepare_native_environment(
    snapshot: Path,
    candidate: Candidate,
    *,
    output: Path,
    default_image: str,
    proxy: str,
    extras: list[str],
    receipt: Path,
) -> tuple[EnvironmentPlan, Path, list[str], str, str]:
    failures: list[dict[str, Any]] = []
    for image in native_images(output, default_image):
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
            for spec in plan.requires_python
        ):
            failures.append({"version": version, "reason": "outside_repository_requires_python"})
            continue
        first_plan = plan
        for branch in range(first_plan.dependency_branches):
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
            requirements = sorted(set(plan.requirements + extras))
            try:
                wheels, pins = prepare_wheelhouse(
                    requirements,
                    output / "wheel-cache",
                    proxy,
                    source_builder_image=image["image"],
                    python_version=version,
                    snapshot=snapshot,
                )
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
                },
            )
            return plan, wheels, pins, image["image"], version
    raise ValueError(
        "No prepared native Python profile satisfies dependencies: " + json.dumps(failures)
    )
