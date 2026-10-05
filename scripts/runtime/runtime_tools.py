import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from scripts import ROOT

MODEL = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
IMAGE = "swebench-sandbox:gemma4-v28"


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--allow-incomplete-model", action="store_true")
    args = parser.parse_args()
    verify_manifest(ROOT / "third_party/wheelhouse")
    try:
        manifest = verify_manifest(args.model)
        print(f"Model verified: {manifest['model_handle']}")
    except (IncompleteAssetError, FileNotFoundError):
        if not args.allow_incomplete_model:
            raise
        print("Model is still copying; inference readiness is pending.")
    print(checked_output("docker", "image", "inspect", args.image, "--format", "{{.Id}}"))
    print(
        "Runtime assets verified. Model loading, LoRA effects and task execution remain untested."
    )


if __name__ == "__main__":
    main()
