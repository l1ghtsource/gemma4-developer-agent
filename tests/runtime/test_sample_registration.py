import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ROOT
from scripts.runtime import run_sample
from scripts.runtime.runtime_tools import sha256


@pytest.fixture
def registration_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    for relative in (
        "scripts/__init__.py",
        "scripts/runtime/__init__.py",
        "scripts/runtime/run_sample.py",
        "scripts/runtime/runtime_tools.py",
        "scripts/runtime/sandbox_storage.py",
        "experiments/README.md",
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    for relative, content in (
        ("runtime/eval.lock", "synthetic pinned environment\n"),
        ("third_party/wheelhouse/download_manifest.json", "{}\n"),
        ("experiments/_splits/cv_v1/manifest.json", "{}\n"),
        ("data/tasks.jsonl", '{"instance_id": "requests_6589"}\n'),
        ("submission/agent.yaml", "name: synthetic\n"),
        ("model/download_manifest.json", '{"model_handle": "synthetic-model/2"}\n'),
        ("skills/gemma4-developer-agent/validation.md", "Declared validation\n"),
        ("skills/gemma4-developer-agent/experiments.md", "Declared experiment contract\n"),
        ("skills/gemma4-developer-agent/startup.md", "Declared startup\n"),
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    monkeypatch.setattr(run_sample, "ROOT", tmp_path)
    monkeypatch.setattr(run_sample, "checked_output", lambda *args: "synthetic-id")
    monkeypatch.setattr(run_sample.subprocess, "check_output", lambda *args, **kwargs: b"")
    return argparse.Namespace(
        exp_id=None,
        task_id="requests_6589",
        submission=tmp_path / "submission",
        model=tmp_path / "model",
        image="synthetic-image",
        stock_environment=True,
        tp=4,
        max_tool_calls=50,
        max_time_minutes=30,
    )


def test_registration_retains_importable_hashed_inputs_without_starting_inference(
    registration_args: argparse.Namespace,
) -> None:
    run = run_sample.register(registration_args, [])
    plan = json.loads((run / "run.json").read_text())
    for relative, expected in plan["config_hashes"].items():
        assert sha256(run / relative) == expected
    assert (run / "splits/eval_ids.txt").read_text() == "requests_6589\n"
    assert json.loads((run / "metrics.json").read_text())["status"] == "planned"
    assert run.name in (run.parent / "README.md").read_text()
    assert (
        "No model inference or task evaluation has run yet."
        not in (run.parent / "README.md").read_text()
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from scripts import ROOT; "
            "from scripts.runtime import run_sample, runtime_tools; "
            "assert ROOT == Path.cwd(); "
            "assert run_sample.ROOT == runtime_tools.ROOT == ROOT; "
            "assert run_sample.register.__annotations__['return'] is Path",
        ],
        cwd=run / "config",
        capture_output=True,
        text=True,
        check=True,
    )


def test_registration_never_replaces_an_existing_run(
    registration_args: argparse.Namespace,
) -> None:
    run = run_sample.register(registration_args, [])
    registration_args.exp_id = run.name
    original = (run / "run.json").read_bytes()
    with pytest.raises(FileExistsError):
        run_sample.register(registration_args, [])
    assert (run / "run.json").read_bytes() == original
