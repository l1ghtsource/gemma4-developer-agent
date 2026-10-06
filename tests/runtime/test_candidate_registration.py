import json
import shutil
from pathlib import Path

import pytest

from gemma4_agent.evaluation import runner
from scripts import ROOT
from scripts.runtime.research_state import tree_digest, verify_snapshot


@pytest.fixture
def candidate_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for relative in (
        "scripts/__init__.py",
        "scripts/validation/__init__.py",
        "scripts/validation/summarize_eval.py",
        "src/gemma4_agent/__init__.py",
        "AGENTS.md",
        "about_task/README.md",
        "experiments/README.md",
        "about_task/gpt_research/deep-research-report.md",
        *("skills/gemma4-developer-agent/" + name for name in runner.CONTEXT),
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    for relative in ("scripts/runtime", "src/gemma4_agent/evaluation"):
        shutil.copytree(
            ROOT / relative, tmp_path / relative, ignore=shutil.ignore_patterns("__pycache__")
        )
    for relative, value in (
        ("runtime/dev_health.json", {}),
        ("runtime/health.json", {"tasks": {}}),
        ("experiments/_splits/cv_v1/manifest.json", {}),
        ("data/tasks.jsonl", {"instance_id": "httpx_3672"}),
        ("data/HARNESS_README.md", {}),
        ("model/download_manifest.json", {"model_handle": "synthetic-model/2"}),
        ("model/generation_config.json", {"top_k": 64}),
    ):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value))
    shutil.copytree(ROOT / "submissions/no-lora-sample", tmp_path / "submissions/no-lora-sample")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "MODEL", tmp_path / "model")
    monkeypatch.setattr(runner, "adapter_names", lambda submission: [])
    monkeypatch.setattr(runner, "official_compaction", lambda sampling=None: {})
    monkeypatch.setattr(runner, "verified_serving_overlay", lambda: (Path("synthetic"), {}))
    monkeypatch.setattr(runner, "checked_output", lambda *args: "synthetic-id")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: b"")
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: "synthetic-version")
    return tmp_path


def test_candidate_registration_freezes_source_limits_and_no_lora_policy(
    candidate_root: Path,
) -> None:
    source = candidate_root / "submissions/no-lora-sample"
    before = tree_digest(source)
    run = candidate_root / "probe"
    run.mkdir()
    runner.populate(
        run,
        ["httpx_3672"],
        {"health_manifest": "runtime/health.json", "docker_digest": "synthetic"},
        [],
        diagnostic=True,
        evidence=None,
        submission_source=source,
        candidate_label="no-lora-sample",
    )
    plan = verify_snapshot(run)
    assert tree_digest(source) == before == plan["candidate_sha256"]
    assert tree_digest(run / "config/submission") == before
    assert plan["harness"]["adapters_registered"] == []
    assert plan["effective_config"]["max_time_minutes"] == 5
    assert plan["effective_config"]["max_tool_calls"] == 45
    assert plan["effective_config"]["max_turns"] == 80
    assert plan["effective_config"]["timeout_seconds"] == 300
    assert plan["effective_config"]["max_output_tokens"] == 8192
    assert plan["effective_http_seed"] is None
    assert plan["seeds"] == []
    assert all(
        a["source_path"].startswith("submissions/no-lora-sample/") for a in plan["solver_artifacts"]
    )
    prompt = run / "config/submission/prompts/system.md"
    prompt.write_text(prompt.read_text() + "Changed candidate\n")
    with pytest.raises(ValueError, match="changed"):
        verify_snapshot(run)
