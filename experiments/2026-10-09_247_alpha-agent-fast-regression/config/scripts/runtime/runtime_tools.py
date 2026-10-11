import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from packaging.utils import parse_wheel_filename

from scripts import ROOT

MODEL = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
IMAGE = "swebench-sandbox:gemma4-v28"
HEALTH_IMAGE = "swebench-sandbox:gemma4-v28-health-py312"
WHEEL_PROFILES = ROOT / "third_party/task-wheel-profiles-all-v1"
DEV_HEALTH = ROOT / "runtime/dev_health.json"


class IncompleteAssetError(ValueError):
    """An expected asset is missing or has not finished copying."""


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_manifest(directory: Path, *, hashes: bool = True) -> dict[str, Any]:
    manifest = json.loads((directory / "download_manifest.json").read_text())
    for entry in manifest["files"]:
        path = directory / entry["path"]
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Manifest path escapes asset directory: {entry['path']}")
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise IncompleteAssetError(f"Asset missing or incomplete: {path}")
        if hashes and sha256(path) != entry["sha256"]:
            raise ValueError(f"Asset hash mismatch: {path}")
    return manifest


def verify_py312_companions(root: Path = ROOT) -> dict[str, Any]:
    """Reject mismatched CP312 binaries before building or using the alternate sandbox."""
    manifest = verify_manifest(root / "third_party/health-py312-wheelhouse")
    expected = {}
    for directory in (root / "data/wheels", root / "third_party/health-wheelhouse"):
        for wheel in directory.glob("*.whl"):
            name, version, _, tags = parse_wheel_filename(wheel.name)
            if any(tag.interpreter == tag.abi == "cp313" for tag in tags):
                expected[name] = max(version, expected.get(name, version))
    actual = {}
    for entry in manifest["files"]:
        name, version, _, tags = parse_wheel_filename(entry["path"])
        if any(tag.interpreter == tag.abi == "cp312" for tag in tags):
            if name in actual:
                raise ValueError(f"Duplicate CP312 companion: {name}")
            actual[name] = version
    if actual != expected:
        raise ValueError(
            f"CP312 companions differ from injector-selected CP313 versions: {actual} != {expected}"
        )
    return manifest


def require_smoke_task(task_id: str, root: Path = ROOT) -> None:
    split = root / "experiments/_splits/cv_v1"
    manifest = json.loads((split / "manifest.json").read_text())
    for name in ("smoke_ids.txt", "dev_ids.txt"):
        if sha256(split / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Frozen split changed: {name}")
        if task_id not in (split / name).read_text().splitlines():
            raise ValueError(f"Task is outside frozen dev smoke: {task_id}")


def checked_output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def verified_task_wheels(task_id: str, profiles: Path, root: Path = ROOT) -> tuple[Path, str]:
    """Validate the exact dependency profile before serving or task evaluation."""
    manifest = json.loads((profiles / "manifest.json").read_text())
    if manifest["dataset_sha256"] != sha256(root / "data/tasks.jsonl"):
        raise ValueError("Wheel profiles differ from the current dataset")
    wheels = manifest["tasks"][task_id]["wheel_hashes"]
    directory = profiles / task_id
    if {p.name for p in directory.glob("*.whl")} != set(wheels):
        raise ValueError("Wheel directory differs from the exact frozen file set")
    for name, expected in wheels.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or sha256(path) != expected:
            raise ValueError(f"Wheel profile differs from its frozen manifest: {name}")
    fingerprint = hashlib.sha256(json.dumps(wheels, sort_keys=True).encode()).hexdigest()
    return directory, fingerprint


def verified_dev_health(root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind the active local environment to retained evaluator-only development evidence."""
    record = json.loads((root / "runtime/dev_health.json").read_text())
    if record["health_manifest"] not in record["input_hashes"]:
        raise ValueError("Active health evidence must have an explicit frozen hash")
    for path, expected in record["input_hashes"].items():
        source = root / path
        if not source.resolve().is_relative_to(root.resolve()) or sha256(source) != expected:
            raise ValueError(f"Active development health input changed: {path}")
    manifest_path = root / record["health_manifest"]
    if not manifest_path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Health evidence must stay inside the project")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("eval_protocol") != "dev" or manifest.get("split_id") != "cv_v1":
        raise ValueError("Active health must use frozen cv_v1 dev, never a holdout")
    return record, manifest


def pinned_httpbin_wheel(task_id: str, profiles: Path) -> Path | None:
    """Apply a base-declared plugin pin skipped by the official wheel injector."""
    task = json.loads((profiles / "manifest.json").read_text())["tasks"][task_id]
    version = task["pins"].get("pytest-httpbin")
    if version is None:
        return None
    names = [name for name in task["wheel_hashes"] if name.startswith(f"pytest_httpbin-{version}-")]
    if len(names) != 1:
        raise ValueError("Expected exactly one base-pinned pytest-httpbin wheel")
    wheel = profiles / task_id / names[0]
    if sha256(wheel) != task["wheel_hashes"][wheel.name]:
        raise ValueError("Base-pinned pytest-httpbin wheel hash mismatch")
    return wheel


def configure_wheel_cache(fingerprint: str, root: Path = ROOT) -> Path:
    """Keep the vendor's sp_base.tar cache separate for each wheel-set fingerprint."""
    if len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("Wheel cache requires a SHA256 fingerprint")
    directory = root / ".runtime/wheel-cache" / fingerprint
    device = os.environ.get("CUDA_VISIBLE_DEVICES")
    if device in {"4", "5", "6"}:
        directory = directory / ("gpu-" + device)
    directory.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(directory)
    tempfile.tempdir = None
    return directory


def check_gpus(tp: int) -> list[dict[str, int]]:
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(selected) != tp or len(set(selected)) != tp or not all(x.isdigit() for x in selected):
        raise ValueError(f"Set CUDA_VISIBLE_DEVICES to {tp} distinct physical GPU indices")
    rows = checked_output(
        "nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"
    ).splitlines()
    available = {
        int(parts[0]): [int(x) for x in parts[1:]] for row in rows if (parts := row.split(","))
    }
    result = []
    for index in map(int, selected):
        used, total = available[index]
        if used > 1024:
            raise ValueError(f"GPU {index} is occupied ({used} MiB); choose a free GPU")
        result.append({"index": index, "memory_used_mib": used, "memory_total_mib": total})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify local runtime assets against measured health."
    )
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--image", default=HEALTH_IMAGE)
    parser.add_argument("--task-id", default="httpx_3672")
    parser.add_argument("--allow-incomplete-model", action="store_true")
    args = parser.parse_args()
    verify_manifest(ROOT / "third_party/wheelhouse")
    image_digest = checked_output("docker", "image", "inspect", args.image, "--format", "{{.Id}}")
    if args.image == HEALTH_IMAGE:
        record, health = verified_dev_health()
        verify_manifest(ROOT / "third_party/health-wheelhouse")
        verify_py312_companions()
        verified_task_wheels(args.task_id, WHEEL_PROFILES)
        if image_digest != record["docker_digest"]:
            raise ValueError("Docker image differs from the measured health environment")
        print(f"Measured development gold health: {record['gold_passed']}/{record['n_planned']}")
        print(f"Selected task health: {health['tasks'][args.task_id]}")
    try:
        manifest = verify_manifest(args.model)
        print(f"Model verified: {manifest['model_handle']}")
    except (IncompleteAssetError, FileNotFoundError):
        if not args.allow_incomplete_model:
            raise
        print("Model is still copying; inference readiness is pending.")
    print(image_digest)
    print(
        "Runtime assets verified. Model loading, LoRA effects and agent task execution remain untested."
    )


if __name__ == "__main__":
    main()
