import json
import shutil
from pathlib import Path

import pytest

from gemma4_agent.evaluation import runner
from gemma4_agent.evaluation.selection import (
    execution_run,
    frozen_selection_ids,
    publish_status,
    register_selection,
    selection_health,
)
from scripts import ROOT
from scripts.runtime.research_state import tree_digest, verify_snapshot
from scripts.runtime.runtime_tools import sha256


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
    for relative, value in (
        ("agent.yaml", {"name": "synthetic", "model": "synthetic-model"}),
        (
            "eval_config.yaml",
            {
                "evaluation": {
                    "timeout_seconds": 300,
                    "max_tool_calls": 45,
                    "max_time_minutes": 5,
                    "max_turns": 80,
                }
            },
        ),
        (
            "configs/sampling.yaml",
            {
                "temperature": 0.2,
                "top_p": 0.95,
                "top_k": 40,
                "max_output_tokens": 8192,
                "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
            },
        ),
    ):
        path = tmp_path / "candidate" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    prompt = tmp_path / "candidate/prompts/system.md"
    prompt.parent.mkdir()
    prompt.write_text("Resolve {problem_description}.\n")
    (tmp_path / "candidate_source.json").write_text(json.dumps({"source": "synthetic"}))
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
    source = candidate_root / "candidate"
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
    assert (run / "config/candidate_source.json").read_bytes() == (
        candidate_root / "candidate_source.json"
    ).read_bytes()
    assert plan["harness"]["adapters_registered"] == []
    assert plan["effective_config"]["max_time_minutes"] == 5
    assert plan["effective_config"]["max_tool_calls"] == 45
    assert plan["effective_config"]["max_turns"] == 80
    assert plan["effective_config"]["timeout_seconds"] == 300
    assert plan["effective_config"]["max_output_tokens"] == 8192
    assert plan["effective_http_seed"] is None
    assert plan["seeds"] == []
    assert all(a["source_path"].startswith("candidate/") for a in plan["solver_artifacts"])
    prompt = run / "config/submission/prompts/system.md"
    prompt.write_text(prompt.read_text() + "Changed candidate\n")
    with pytest.raises(ValueError, match="changed"):
        verify_snapshot(run)


@pytest.fixture
def selection_parent(candidate_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = candidate_root
    pools = {
        "dev": ["dev_1"],
        "selection": ["selection_1", "selection_2"],
        "final_holdout": ["final_1"],
    }
    split = root / "experiments/_splits/cv_v1"
    hashes = {}
    for name, ids in pools.items():
        path = split / f"{name}_ids.txt"
        path.write_text("\n".join(ids) + "\n")
        hashes[path.name] = sha256(path)
    (split / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_sha256": sha256(root / "data/tasks.jsonl"),
                "files_sha256": hashes,
                "counts": {name: {"n": len(ids)} for name, ids in pools.items()},
            }
        )
    )
    closed = root / ".runtime/closed-health/audit/health_manifest.json"
    closed.parent.mkdir(parents=True)
    closed.write_text(
        json.dumps(
            {
                "split_id": "cv_v1",
                "eval_protocol": "gold_all",
                "tasks": {
                    iid: {
                        "repo": "synthetic/repo",
                        "env_healthy": iid != "selection_2",
                        "reason": "private",
                    }
                    for ids in pools.values()
                    for iid in ids
                },
            }
        )
    )
    recovery = root / "runtime/recovery.json"
    recovery.write_text(
        json.dumps(
            {
                "closed_evaluator_source": str(closed.relative_to(root)),
                "closed_source_sha256": sha256(closed),
            }
        )
    )
    binding = {
        "health_manifest": "runtime/health.json",
        "docker_digest": "synthetic",
        "evidence_recovery": "runtime/recovery.json",
    }
    monkeypatch.setattr(runner, "preflight", lambda: (binding, []))
    parent = root / "experiments/2026-10-06_001_no-lora-sample"
    parent.mkdir()
    (parent / "experiment.md").write_text("# Synthetic dev parent\n")
    runner.populate(
        parent,
        pools["dev"],
        binding,
        [],
        diagnostic=False,
        evidence=None,
        submission_source=root / "candidate",
        candidate_label="no-lora-sample",
    )
    (parent / "metrics.json").write_text(
        json.dumps(
            {
                "status": "done",
                "incomplete": False,
                "derived": {"n_eval": 1},
            }
        )
    )
    return parent


def test_selection_registration_keeps_solver_identical_and_outputs_closed(
    selection_parent: Path,
) -> None:
    root = selection_parent.parent.parent
    public = register_selection(selection_parent)
    assert "_002_" in public.name
    plan = verify_snapshot(public)
    assert plan["eval_protocol"] == "selection"
    assert plan["parent_exp"] == selection_parent.name
    assert plan["planned_observations"] == 2
    assert tree_digest(public / "config/submission") == tree_digest(
        selection_parent / "config/submission"
    )
    assert not (public / "config/health_manifest.json").exists()
    assert not (public / "artifacts").exists()
    assert not (public / "per_task.jsonl").exists()
    private = execution_run(public, root)
    assert private == root / ".runtime/closed-selection" / public.name
    health = json.loads((private / "config/health_manifest.json").read_text())
    assert set(health["tasks"]) == {"selection_1", "selection_2"}
    assert health["tasks"]["selection_2"]["env_healthy"] is False
    assert "reason" not in health["tasks"]["selection_2"]


def test_selection_publication_excludes_task_feedback(selection_parent: Path) -> None:
    root = selection_parent.parent.parent
    public = register_selection(selection_parent)
    private = execution_run(public, root)
    (private / "metrics.json").write_text(
        json.dumps(
            {
                "status": "aborted",
                "incomplete": True,
                "current_observation": {"instance_id": "secret_case"},
                "error": "private verifier failure",
                "messages": ["secret_case"],
                "progress": {
                    "completed": 2,
                    "planned": 2,
                    "observed_passes": 1,
                    "instance_id": "secret_case",
                },
                "derived": {
                    "n_eval": 2,
                    "n_solved": 1,
                    "resolve_rate_all": 0.5,
                    "per_task": ["secret_case"],
                },
            }
        )
    )
    publish_status(private, root)
    metrics = json.loads((public / "metrics.json").read_text())
    assert metrics["derived"]["resolve_rate_all"] == 0.5
    assert metrics["progress"]["completed"] == 2
    assert "secret_case" not in json.dumps(metrics)
    assert "private verifier failure" not in json.dumps(metrics)


def test_selection_rejects_changed_execution_registration(selection_parent: Path) -> None:
    root = selection_parent.parent.parent
    public = register_selection(selection_parent)
    private = execution_run(public, root)
    (private / "run.json").write_text((private / "run.json").read_text() + "\n")
    with pytest.raises(ValueError, match="execution registration changed"):
        execution_run(public, root)


def test_selection_rejects_incomplete_parent(selection_parent: Path) -> None:
    (selection_parent / "metrics.json").write_text(
        json.dumps({"status": "running", "incomplete": True})
    )
    with pytest.raises(ValueError, match="complete registered dev parent"):
        register_selection(selection_parent)


def test_selection_rejects_pool_overlap(selection_parent: Path) -> None:
    root = selection_parent.parent.parent
    split = root / "experiments/_splits/cv_v1"
    path = split / "final_holdout_ids.txt"
    path.write_text("selection_1\n")
    manifest = json.loads((split / "manifest.json").read_text())
    manifest["files_sha256"][path.name] = sha256(path)
    (split / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlap"):
        frozen_selection_ids(root)


def test_selection_rejects_changed_health_evidence(selection_parent: Path) -> None:
    root = selection_parent.parent.parent
    source = root / ".runtime/closed-health/audit/health_manifest.json"
    source.write_text(source.read_text() + "\n")
    binding = json.loads((selection_parent / "run.json").read_text())["harness"][
        "local_environment_binding"
    ]
    with pytest.raises(ValueError, match="health evidence changed"):
        selection_health(root, binding, ["selection_1", "selection_2"])
