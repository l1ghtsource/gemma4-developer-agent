import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.evaluation.kaggle_pool import jobs, metrics, model_manifest_digest, reusable_probe


def test_model_manifest_uses_explicit_workspace_from_frozen_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    manifest = root / "models/gemma-4-31b-it-qat-w4a16-ct/download_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"revision":"actual-scored-QAT"}')
    frozen = root / ".runtime/frozen-source"
    frozen.mkdir(parents=True)
    monkeypatch.chdir(frozen)
    assert model_manifest_digest(root) == hashlib.sha256(manifest.read_bytes()).hexdigest()


@pytest.fixture
def rows() -> list[dict]:
    return [
        {
            "instance_id": str(i),
            "repo": "owner/project",
            "resolved": i != 1,
            "outcome": "fail" if i == 1 else "pass",
            "phase1_l4_virtual_s": 250,
            "l4_clock_complete": True,
        }
        for i in range(3)
    ]


def test_fixed_denominator_includes_budget_suffix_and_all_failures(rows: list[dict]) -> None:
    result = metrics(rows, ["0", "1", "2"], 400)
    assert result["n_eval"] == 3
    assert result["resolve_rate_all"] == pytest.approx(2 / 3)
    assert result["resolve_rate_healthy"] is None
    budget = result["l4_virtual"]
    assert budget["completed_before_scaled_budget"] == 2
    assert budget["budget_prefix_resolve_rate_all"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("ids", [["0", "1"], ["0", "1", "2", "3"]])
def test_incomplete_or_unplanned_observations_cannot_be_promoted(
    rows: list[dict], ids: list[str]
) -> None:
    with pytest.raises(ValueError, match="observations"):
        metrics(rows, ids, 0)


def test_duplicate_results_cannot_overwrite_a_failure(rows: list[dict]) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        metrics([*rows, rows[0]], ["0", "1", "2"], 0)


def test_missing_usage_cannot_pass_the_fitted_reserve_rule(rows: list[dict]) -> None:
    complete = metrics(rows, ["0", "1", "2"], 0)["l4_virtual"]
    assert complete["passes_fitted_reserve_rule"]
    assert not complete["real_l4_qualified"]
    rows[0]["l4_clock_complete"] = False
    partial = metrics(rows, ["0", "1", "2"], 0)["l4_virtual"]
    assert partial["projected_with_reserve_s"] == complete["projected_with_reserve_s"]
    assert not partial["passes_fitted_reserve_rule"]


@pytest.fixture
def probes(tmp_path: Path) -> tuple[Path, Path]:
    old, current = tmp_path / "old", tmp_path / "current"
    for run in (old, current):
        backend = run / "config/validation-backend/backend.py"
        backend.parent.mkdir(parents=True)
        backend.write_text("pinned backend")
        plan: dict[str, Any] = dict.fromkeys(
            (
                "candidate_sha256",
                "effective_config",
                "harness",
                "model_manifest_sha256",
                "sandbox_uv",
                "budget_overlay",
            ),
            "identical",
        )
        plan["input_hashes"] = {
            "config/validation-backend/backend.py": hashlib.sha256(backend.read_bytes()).hexdigest()
        }
        (run / "run.json").write_text(json.dumps(plan))
    result = old / "artifacts/fixture/observation.json"
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps({"resolved": True, "http_sampling_errors": [], "l4_clock_complete": True})
    )
    return old, current


def test_passing_identical_probe_keeps_evidence_lineage(probes: tuple[Path, Path]) -> None:
    old, current = probes
    assert reusable_probe(old, current, "fixture")
    evidence = json.loads((current / "reused_evidence.json").read_text())
    assert evidence["source"] == str(old)
    result = old / "artifacts/fixture/observation.json"
    assert evidence["observation_sha256"] == hashlib.sha256(result.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "field",
    [
        "candidate_sha256",
        "effective_config",
        "harness",
        "model_manifest_sha256",
        "sandbox_uv",
        "budget_overlay",
        "serving_parser_overlay",
    ],
)
def test_changed_runtime_or_solver_requires_fresh_probe(
    probes: tuple[Path, Path], field: str
) -> None:
    old, current = probes
    plan = json.loads((current / "run.json").read_text())
    plan[field] = "changed"
    (current / "run.json").write_text(json.dumps(plan))
    assert not reusable_probe(old, current, "fixture")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("resolved", False),
        ("http_sampling_errors", ["missing temperature"]),
        ("l4_clock_complete", False),
    ],
)
def test_failed_or_unqualified_probe_cannot_be_reused(
    probes: tuple[Path, Path], field: str, value: object
) -> None:
    old, current = probes
    result = old / "artifacts/fixture/observation.json"
    row = json.loads(result.read_text())
    row[field] = value
    result.write_text(json.dumps(row))
    assert not reusable_probe(old, current, "fixture")


def test_tampered_frozen_probe_inputs_are_rejected(probes: tuple[Path, Path]) -> None:
    old, current = probes
    for run in (old, current):
        (run / "config/validation-backend/backend.py").write_text("tampered backend")
    with pytest.raises(ValueError, match="input changed"):
        reusable_probe(old, current, "fixture")


@pytest.mark.parametrize("sdk_overlay", [False, True])
def test_cleanup_failure_keeps_observation_and_does_not_cancel_the_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sdk_overlay: bool
) -> None:
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    from scripts.runtime.research_state import tree_digest

    plan = {"validation_data": str(tmp_path / "data")}
    sdk = run / "config/evaluation-sdk"
    if sdk_overlay:
        sdk.mkdir(parents=True)
        (sdk / "package.py").write_text("frozen SDK")
        plan["evaluation_sdk_sha256"] = tree_digest(sdk)
    (run / "run.json").write_text(json.dumps(plan))
    completed = []

    class Process:
        pid = 99999999
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def spawn(*args: str, **kwargs: Any) -> Process:
        paths = kwargs["env"]["PYTHONPATH"].split(":")
        assert paths == ([str(sdk)] if sdk_overlay else []) + [
            str(run / "config/src"),
            str(run / "config"),
        ]
        iid = args[args.index("--iid") + 1]
        observation = run / "artifacts" / iid / "observation.json"
        observation.parent.mkdir(parents=True)
        observation.write_text(json.dumps({"instance_id": iid, "resolved": False}))
        completed.append(iid)
        return Process()

    def cleanup(path: Path) -> None:
        if path.name.startswith("first-"):
            raise OSError("Restricted leftover")
        path.rmdir()

    monkeypatch.setattr("gemma4_agent.evaluation.kaggle_pool.asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr("gemma4_agent.evaluation.kaggle_pool.cleanup_workers", lambda *args: None)
    monkeypatch.setattr("gemma4_agent.evaluation.kaggle_pool.remove_sandbox", cleanup)
    monkeypatch.setattr(
        "gemma4_agent.evaluation.kaggle_pool.rebuild", lambda *args, **kwargs: {"progress": {}}
    )
    asyncio.run(
        jobs(tmp_path, [run], ["first", "second"], [8440], 1, startup_s=0, diagnostic=False)
    )
    assert completed == ["first", "second"]
    assert (run / "artifacts/first/observation.json").is_file()
    errors = list((tmp_path / ".runtime/pool-cleanup-errors").glob("*.json"))
    assert len(errors) == 1
    assert json.loads(errors[0].read_text())["error"] == "Restricted leftover"
