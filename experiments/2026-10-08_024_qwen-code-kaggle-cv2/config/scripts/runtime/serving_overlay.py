import json
import os
from pathlib import Path
from typing import Any

from scripts import ROOT
from scripts.runtime.runtime_tools import sha256

OVERLAY_WHEEL = "prometheus_fastapi_instrumentator-8.1.0-py3-none-any.whl"


def verified_serving_overlay(root: Path = ROOT) -> tuple[Path, dict[str, Any]]:
    directory = root / "third_party/wheelhouse"
    manifest = json.loads((directory / "download_manifest.json").read_text())
    entry = next((r for r in manifest["files"] if r["path"] == OVERLAY_WHEEL), None)
    if entry is None:
        raise ValueError("Official serving overlay is missing from the wheelhouse manifest")
    wheel = directory / OVERLAY_WHEEL
    if (
        not wheel.resolve().is_relative_to(directory.resolve())
        or wheel.stat().st_size != entry["bytes"]
        or sha256(wheel) != entry["sha256"]
    ):
        raise ValueError("Official serving overlay differs from its frozen wheel")
    return wheel, {
        "package": "prometheus-fastapi-instrumentator",
        "version": "8.1.0",
        "wheel": str(wheel.relative_to(root)),
        "sha256": entry["sha256"],
        "scope": "vLLM child process import path only; evaluator environment unchanged",
        "purpose": "Resolve FastAPI included-router HTTP 500 in Instrumentator 7.1",
        "source": "https://github.com/trallnag/prometheus-fastapi-instrumentator/pull/371",
        "metadata_exception": (
            "Instrumentator 8.1 declares Starlette >=1; retained Starlette is 0.52.1. "
            "Functional serving compatibility is checked separately; no clean dependency claim."
        ),
    }


def apply_serving_overlay(server: Any, wheel: Path) -> None:
    original_build_env = server.build_env

    def build_env() -> dict[str, str]:
        environment = dict(original_build_env())
        existing = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = str(wheel) + (os.pathsep + existing if existing else "")
        return environment

    server.build_env = build_env
