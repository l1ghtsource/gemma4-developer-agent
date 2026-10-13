import subprocess
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.campaign import (
    evict_completed_images,
    run_campaign,
    verify_registration,
)
from gemma4_agent.trajectories.contracts import digest, write_json


@pytest.fixture
def campaign(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    experiment = tmp_path / "experiment"
    root = tmp_path / "collection"
    write_json(experiment / "splits/task_ids.json", ["one", "two"])
    write_json(experiment / "artifacts/gate.json", {"passed": True})
    root.mkdir()
    (root / "tasks.jsonl").write_text('{"instance_id":"one"}\n{"instance_id":"two"}\n')
    run = {
        "cohort_root": str(root),
        "input_hashes": {"artifacts/gate.json": digest(experiment / "artifacts/gate.json")},
        "cohort_input_hashes": {"tasks.jsonl": digest(root / "tasks.jsonl")},
        "search_budget": {"planned_tasks": 2},
        "compatibility_gate": {"path": "artifacts/gate.json"},
        "server_pid": 1234,
        "effective_config": {"workers": 8},
        "runtime_operations": {
            "teacher_dependencies": "pinned-dependencies",
            "execution_python": "unresolved-python",
        },
    }
    write_json(experiment / "run.json", run)
    write_json(
        experiment / "registrations/initial.json", {"run_sha256": digest(experiment / "run.json")}
    )
    return experiment, root, run


@pytest.mark.parametrize("mutation", ["source", "order", "registration"])
def test_campaign_rejects_changed_frozen_inputs(
    campaign: tuple[Path, Path, dict[str, Any]], mutation: str
) -> None:
    experiment, root, _ = campaign
    assert verify_registration(experiment)["search_budget"]["planned_tasks"] == 2
    if mutation == "source":
        write_json(experiment / "artifacts/gate.json", {"passed": False})
    elif mutation == "order":
        write_json(experiment / "splits/task_ids.json", ["two", "one"])
    else:
        write_json(experiment / "run.json", {"cohort_root": str(root)})
    with pytest.raises(ValueError, match="changed"):
        verify_registration(experiment)


def test_campaign_owns_pool_and_repeats_audit_before_stopping_server(
    campaign: tuple[Path, Path, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment, root, _ = campaign
    calls: list[list[str]] = []
    stopped: list[tuple[int, int]] = []

    class Pool:
        pid = 999
        returncode = 0

        def __init__(self, command: list[str], **kwargs: Any) -> None:
            calls.append(command)
            assert command[0] == "unresolved-python"
            assert command[1].endswith("scripts/runtime/legacy_archive_collect.py")
            assert kwargs["start_new_session"] is True
            for iid in ("one", "two"):
                write_json(root / "artifacts" / iid / "result.json", {"accepted": True})

        def poll(self) -> int:
            return self.returncode

    def execute(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if "audit" in command:
            (root / "sft-approved.jsonl").write_text("verified reasoning\n")
            write_json(
                root / "automatic-approval.json",
                {
                    "complete": True,
                    "accepted": 2,
                    "dataset_sha256": digest(root / "sft-approved.jsonl"),
                },
            )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("gemma4_agent.trajectories.campaign.verify_server", lambda *_: None)
    monkeypatch.setattr(
        "gemma4_agent.trajectories.campaign.evict_completed_images", lambda *_: None
    )
    monkeypatch.setattr("gemma4_agent.trajectories.campaign.subprocess.Popen", Pool)
    monkeypatch.setattr("gemma4_agent.trajectories.campaign.subprocess.run", execute)
    monkeypatch.setattr("gemma4_agent.trajectories.campaign.os.getpgid", lambda pid: pid)
    monkeypatch.setattr(
        "gemma4_agent.trajectories.campaign.os.killpg", lambda pid, sig: stopped.append((pid, sig))
    )
    result = run_campaign(experiment, tmp_path / "state")
    assert result["status"] == "complete"
    assert result["accepted"] == 2
    assert calls[1][2:4] == ["scripts.trajectories.collect", "audit"]
    assert calls[2][2] == "scripts.trajectories.report"
    assert stopped[0][0] == 1234
    with pytest.raises(ValueError, match="duplicate"):
        run_campaign(experiment, tmp_path / "state")


def test_image_eviction_keeps_alias_shared_with_pending_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence = tmp_path / "evidence"
    write_json(evidence / "image-archive.json", {"image_id": "sha256:shared"})
    write_json(
        tmp_path / "manifest.json",
        {"bindings": {iid: {"evidence": str(evidence)} for iid in ("one", "two")}},
    )
    write_json(tmp_path / "config.json", {"docker_host": "owned-daemon"})

    def forbidden(*_: Any, **kwargs: Any) -> None:
        pytest.fail("A pending task's shared environment must not be evicted")

    monkeypatch.setattr("gemma4_agent.trajectories.campaign.subprocess.run", forbidden)
    removed: set[str] = set()
    evict_completed_images(tmp_path, ["one", "two"], {"one"}, removed, tmp_path / "cache.log")
    assert removed == set()
