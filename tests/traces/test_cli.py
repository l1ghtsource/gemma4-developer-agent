import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.traces.cli import build_parser, build_report, main
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.jobs import Job, write_status


def row(identifier: str, repo: str) -> dict[str, object]:
    return {
        "instance_id": identifier,
        "repo": repo,
        "base_commit": "a" * 40,
        "problem_statement": "Fix it.",
        "patch": "+x = 1\n",
        "test_patch": "",
        "created_at": "2024-01-01",
        "image_name": "img",
        "language": "python",
        "license": "MIT",
        "interface": "",
        "FAIL_TO_PASS": ["t.py::test_a"],
        "PASS_TO_PASS": [],
        "install_config": {"test_cmd": "pytest -rA", "log_parser": "parse_log_pytest"},
        "meta": {
            "llm_metadata": {
                "detected_issues": {},
                "intent_completeness": "complete",
                "test_alignment_issues": [],
            }
        },
    }


def select_campaign(tmp_path: Path, count: int = 2) -> Path:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row(f"r__r-{i}", f"r{i}/r")) + "\n" for i in range(count)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": []}))
    campaign = tmp_path / "campaign"
    main(
        [
            "select",
            "--rows",
            str(rows),
            "--campaign",
            str(campaign),
            "--cv2-manifest",
            str(manifest),
            "--revision",
            "abc",
        ]
    )
    return campaign


def test_select_writes_tasks_and_funnel(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(row(f"r__r-{i}", f"r{i}/r")) + "\n" for i in range(3)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": [{"repo": "r0/r"}]}))
    campaign = tmp_path / "campaign"
    main(
        [
            "select",
            "--rows",
            str(rows),
            "--campaign",
            str(campaign),
            "--cv2-manifest",
            str(manifest),
            "--size",
            "5",
            "--revision",
            "abc",
        ]
    )
    assert len((campaign / "tasks.jsonl").read_text().splitlines()) == 2
    assert json.loads((campaign / "selection_funnel.json").read_text())["excluded_repository"] == 1
    assert json.loads((campaign / "source.json").read_text())["revision"] == "abc"


def test_report_summarizes_statuses(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path)
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0, compacted=False))
    jobs = campaign / "jobs"
    write_status(jobs / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    write_status(jobs / "gate" / "r__r-1" / "all", {"status": "gate_failed"})
    write_status(
        jobs / "rollout" / "r__r-0" / "bounded",
        {"status": "rollout_done", "resolved": False, "cost": cost},
    )
    write_status(
        jobs / "rollout" / "r__r-0" / "u1",
        {"status": "rollout_done", "resolved": True, "cost": cost},
    )
    write_status(
        jobs / "ladder" / "r__r-0" / "all",
        {"status": "accepted", "level": "L1", "cost_before": cost, "cost_after": cost},
    )
    report = build_report(campaign)
    assert report["selection"]["selected"] == 2
    assert report["funnel"] == {"accepted": 1, "gate_failed": 1}
    assert report["headroom"]["unbounded_pass_at_k"] == 1.0
    assert report["costs"]["tool_calls"]["bounded"]["count"] == 1
    assert list(report["costs"]) == ["l4_seconds", "tool_calls", "output_tokens"]
    assert list(report["costs"]["l4_seconds"]) == [
        "bounded",
        "unbounded_solved",
        "accepted_before",
        "accepted_after",
    ]
    assert report["levels"] == {"L1": 1}
    assert [example["task_id"] for example in report["examples"]] == ["r__r-0"]
    assert report["examples"][0]["level"] == "L1"
    assert report["examples"][0]["before"]["tools"] == []
    main(["report", "--campaign", str(campaign)])
    markdown = (campaign / "report.md").read_text()
    assert "## Selection funnel" in markdown
    assert "## Execution funnel" in markdown
    assert (campaign / "metrics.json").is_file()


def test_report_examples_pick_the_largest_savings_and_load_tools(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    campaign = select_campaign(tmp_path, count=5)
    ids = [f"r__r-{i}" for i in range(5)]
    large = asdict(trace_cost([(1000, 1000)], 5, 100.0, compacted=False))
    small = asdict(trace_cost([(1000, 100)], 1, 5.0, compacted=False))
    jobs = campaign / "jobs"
    for task_id in ids:
        write_status(jobs / "gate" / task_id / "all", {"status": "gate_passed"})
    saving = [(ids[0], "L1", large, small), (ids[1], "L2", large, small)]
    saving += [(ids[2], "native", large, small), (ids[3], "L3", small, small)]
    saving += [(ids[4], "L1", large, large)]
    read = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    submit = {
        "id": "c2",
        "type": "function",
        "function": {"name": "submit_patch", "arguments": "{}"},
    }
    system = [{"role": "user", "content": "task"}]
    after_audit = tmp_path / "after"
    audit(
        after_audit,
        [
            {
                "request": {"messages": system},
                "message": {"role": "assistant", "content": None, "tool_calls": [submit]},
            },
            {
                "request": {"messages": system},
                "message": {"role": "assistant", "content": "done"},
            },
        ],
    )
    before_audit = jobs / "rollout" / ids[0] / "u1" / "audit"
    audit(
        before_audit,
        [
            {
                "request": {"messages": system},
                "message": {"role": "assistant", "content": None, "tool_calls": [read]},
            },
            {
                "request": {"messages": system},
                "message": {"role": "assistant", "content": "done"},
            },
        ],
    )
    for task_id, level, before, after in saving:
        status = {
            "status": "accepted",
            "level": level,
            "sample": "u1",
            "audit": str(after_audit),
            "cost_before": before,
            "cost_after": after,
        }
        write_status(jobs / "ladder" / task_id / "all", status)
    examples = build_report(campaign)["examples"]
    assert [item["task_id"] for item in examples] == [ids[0], ids[1], ids[3]]
    assert examples[0]["before"]["tools"] == ["read_file"]
    assert examples[0]["after"]["tools"] == ["submit_patch"]
    assert examples[0]["before"]["tool_calls"] == 5
    assert examples[0]["after"]["output_tokens"] == 100
    assert examples[1]["before"]["tools"] == []


def test_pull_records_local_digests_without_pulling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path)
    commands: list[list[str]] = []

    def fake_run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        commands.append(argv)
        assert argv[:3] == ["docker", "image", "inspect"], "pull must not run"
        return subprocess.CompletedProcess(argv, 0, stdout="img@sha256:abc\n", stderr="")

    monkeypatch.setattr("gemma4_agent.traces.cli.subprocess.run", fake_run)
    main(["pull", "--campaign", str(campaign)])
    images = json.loads((campaign / "images.json").read_text())
    assert images == {"r__r-0": "img@sha256:abc", "r__r-1": "img@sha256:abc"}
    assert len(commands) == 2


def test_rollout_stops_when_a_model_server_is_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path)
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: port != 8601)
    with pytest.raises(SystemExit, match="8601"):
        main(["rollout", "--campaign", str(campaign), "--ports", "8600,8601"])


def test_rollout_assigns_ports_round_robin_to_pending_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=1)
    write_status(campaign / "jobs" / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    queued: list[Job] = []

    def fake_pool(jobs: list[Job], worker: Any, *, max_workers: int) -> list[dict[str, str]]:
        queued.extend(jobs)
        return [{"status": "rollout_done"} for _ in jobs]

    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", fake_pool)
    main(
        [
            "rollout",
            "--campaign",
            str(campaign),
            "--ports",
            "8600,8601",
            "--unbounded-samples",
            "2",
        ]
    )
    assert [(job.sample, job.port) for job in queued] == [
        ("bounded", 8600),
        ("u1", 8601),
        ("u2", 8600),
    ]


def test_main_resolves_the_campaign_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    seen: list[Path] = []
    monkeypatch.setattr(
        "gemma4_agent.traces.cli.command_report",
        lambda args: seen.append(args.campaign),
    )
    main(["report", "--campaign", "relative/campaign"])
    assert seen == [(tmp_path / "relative/campaign").resolve()]
    assert seen[0].is_absolute()


def test_inspect_does_not_require_a_campaign() -> None:
    args: argparse.Namespace = build_parser().parse_args(["inspect", "--run", "audit"])
    assert args.campaign is None
