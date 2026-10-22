import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

from gemma4_agent.traces import serving
from gemma4_agent.traces.cli import build_parser, build_report, main
from gemma4_agent.traces.cost import trace_cost
from gemma4_agent.traces.export import package_digest
from gemma4_agent.traces.hints import HintRecord, read_hints, write_hints_file
from gemma4_agent.traces.jobs import Job, read_status, write_status
from tests.traces.conftest import TEST_PATCH

AuditWriter = Callable[[Path, list[dict[str, Any]]], None]


def row(identifier: str, repo: str, test_patch: str = "") -> dict[str, object]:
    return {
        "instance_id": identifier,
        "repo": repo,
        "base_commit": "a" * 40,
        "problem_statement": "Fix it.",
        "patch": "+x = 1\n",
        "test_patch": test_patch,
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


def select_campaign(tmp_path: Path, count: int = 2, test_patch: str = "") -> Path:
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "".join(json.dumps(row(f"r__r-{i}", f"r{i}/r", test_patch)) + "\n" for i in range(count))
    )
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
    rows.write_text("".join(json.dumps(row(f"r__r-{i}", f"r{i}/r{i}")) + "\n" for i in range(3)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": [{"repo": "r0/r0"}]}))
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


def test_select_excludes_an_earlier_campaign_and_records_the_salt(tmp_path: Path) -> None:
    (tmp_path / "earlier").mkdir()
    earlier = select_campaign(tmp_path / "earlier", 2)  # repositories r0/r and r1/r
    rows = tmp_path / "rows.jsonl"
    heldout_rows = [
        row("o__r-1", "other-owner/r"),
        row("f__f-0", "fresh/f"),
        row("f__f-1", "fresh/f"),
        row("f__f-2", "fresh/f"),
        row("g__g-0", "g/g"),
    ]
    rows.write_text("".join(json.dumps(item) + "\n" for item in heldout_rows))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"metadata": []}))
    campaign = tmp_path / "heldout"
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
            "--salt",
            "lora-signal-heldout-v1",
            "--per-repo",
            "2",
            "--exclude-campaign",
            str(earlier),
        ]
    )
    selected = [
        json.loads(line)["repo"] for line in (campaign / "tasks.jsonl").read_text().splitlines()
    ]
    assert sorted(selected) == ["fresh/f", "fresh/f", "g/g"]
    funnel = json.loads((campaign / "selection_funnel.json").read_text())
    assert funnel["seen_repository"] == 1
    source = json.loads((campaign / "source.json").read_text())
    assert source["salt"] == "lora-signal-heldout-v1"
    assert source["per_repo"] == 2
    assert source["excluded_campaigns"] == [str(earlier.resolve())]


def test_select_keeps_the_pilot_defaults(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path)
    source = json.loads((campaign / "source.json").read_text())
    assert source["salt"] == "compact-traces-pilot-v1"
    assert source["per_repo"] == 3
    assert source["excluded_campaigns"] == []


def test_report_summarizes_statuses(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path)
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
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
    assert report["unbounded_samples"] is None
    assert [example["task_id"] for example in report["examples"]] == ["r__r-0"]
    assert report["examples"][0]["level"] == "L1"
    assert report["examples"][0]["before"]["tools"] == []
    main(["report", "--campaign", str(campaign)])
    markdown = (campaign / "report.md").read_text()
    assert "## Selection funnel" in markdown
    assert "## Execution funnel" in markdown
    assert (campaign / "metrics.json").is_file()


def test_report_counts_compaction_and_rows_by_kind(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path)
    compacted = asdict(trace_cost([(1000, 100), (900, 300), (1100, 50)], 1, 5.0, summaries=1))
    plain = asdict(trace_cost([(1000, 100)], 1, 5.0))
    jobs = campaign / "jobs"
    for task_id, cost in (("r__r-0", compacted), ("r__r-1", plain)):
        write_status(jobs / "gate" / task_id / "all", {"status": "gate_passed"})
        write_status(
            jobs / "ladder" / task_id / "all",
            {"status": "accepted", "level": "native", "cost_before": cost, "cost_after": cost},
        )
    (campaign / "dataset.jsonl").write_text(
        "".join(json.dumps({"row_kind": kind}) + "\n" for kind in ("agent", "summary", "agent"))
    )
    assert build_report(campaign)["compaction"] == {
        "accepted_compacted": 1,
        "summarization_requests": 1,
        "agent_rows": 2,
        "summary_rows": 1,
    }


def test_report_compaction_is_empty_before_the_first_export(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path, count=1)
    assert build_report(campaign)["compaction"] == {
        "accepted_compacted": 0,
        "summarization_requests": 0,
        "agent_rows": 0,
        "summary_rows": 0,
    }


def test_report_funnel_names_pull_and_rollout_failures(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path, count=4)
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    jobs = campaign / "jobs"
    (campaign / "images.json").write_text(
        json.dumps({"r__r-0": "pull_failed: x", "r__r-1": "img@sha256:a", "r__r-2": "img@sha256:b"})
    )
    write_status(jobs / "gate" / "r__r-1" / "all", {"status": "gate_passed"})
    write_status(jobs / "rollout" / "r__r-1" / "bounded", {"status": "rollout_error"})
    write_status(
        jobs / "rollout" / "r__r-1" / "bounded.attempt1", {"status": "rollout_done", "cost": cost}
    )
    write_status(jobs / "gate" / "r__r-2" / "all", {"status": "gate_passed"})
    write_status(
        jobs / "ladder" / "r__r-2" / "all",
        {"status": "ladder_error", "error": "rollouts_incomplete"},
    )
    write_status(jobs / "gate" / "r__r-3" / "all", {"status": "gate_error"})
    assert build_report(campaign)["funnel"] == {
        "gate_error": 1,
        "pull_failed": 1,
        "rollout_error": 2,
    }


def test_report_tolerates_an_unreadable_audit_path(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path, count=1)
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    not_a_directory = tmp_path / "audit-file"
    not_a_directory.write_text("")
    jobs = campaign / "jobs"
    write_status(jobs / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    status = {
        "status": "accepted",
        "level": "L1",
        "sample": "u1",
        "audit": str(not_a_directory),
        "cost_before": cost,
        "cost_after": cost,
    }
    write_status(jobs / "ladder" / "r__r-0" / "all", status)
    examples = build_report(campaign)["examples"]
    assert examples[0]["after"]["tools"] == []


def test_report_examples_pick_the_largest_savings_and_load_tools(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    campaign = select_campaign(tmp_path, count=5)
    ids = [f"r__r-{i}" for i in range(5)]
    large = asdict(trace_cost([(1000, 1000)], 5, 100.0))
    small = asdict(trace_cost([(1000, 100)], 1, 5.0))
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
    assert not list(campaign.glob("*.tmp"))


def test_pull_retries_earlier_failures_and_keeps_good_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path)
    (campaign / "images.json").write_text(
        json.dumps({"r__r-0": "pull_failed: timeout", "r__r-1": "img@sha256:keep"})
    )

    def fake_run(argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        assert argv[:3] == ["docker", "image", "inspect"], "image is already local"
        return subprocess.CompletedProcess(argv, 0, stdout="img@sha256:new\n", stderr="")

    monkeypatch.setattr("gemma4_agent.traces.cli.subprocess.run", fake_run)
    main(["pull", "--campaign", str(campaign)])
    images = json.loads((campaign / "images.json").read_text())
    assert images == {"r__r-0": "img@sha256:new", "r__r-1": "img@sha256:keep"}


def test_rollout_stops_when_a_model_server_is_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=1)
    write_status(campaign / "jobs" / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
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


def test_rollout_without_the_bounded_run_queues_only_the_unbounded_samples(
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
            "--unbounded-samples",
            "2",
            "--no-bounded",
        ]
    )
    assert [job.sample for job in queued] == ["u1", "u2"]
    samples = json.loads((campaign / "rollout_samples.json").read_text())
    assert samples == {"unbounded_samples": 2}


def test_rollout_records_the_largest_requested_sample_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=1)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", lambda jobs, worker, **_: [])
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    samples = campaign / "rollout_samples.json"
    main(["rollout", "--campaign", str(campaign), "--unbounded-samples", "2"])
    assert json.loads(samples.read_text()) == {"unbounded_samples": 2}
    main(["rollout", "--campaign", str(campaign), "--unbounded-samples", "1"])
    assert json.loads(samples.read_text()) == {"unbounded_samples": 2}
    main(["rollout", "--campaign", str(campaign), "--unbounded-samples", "4"])
    assert json.loads(samples.read_text()) == {"unbounded_samples": 4}
    assert build_report(campaign)["unbounded_samples"] == 4


def test_rollout_does_not_check_health_when_nothing_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=1)
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    jobs = campaign / "jobs"
    write_status(jobs / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    for sample in ("bounded", "u1"):
        status = {"status": "rollout_done", "resolved": False, "cost": cost}
        write_status(jobs / "rollout" / "r__r-0" / sample, status)
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: False)
    main(["rollout", "--campaign", str(campaign), "--unbounded-samples", "1"])


def test_gate_skips_tasks_whose_image_failed_to_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path)
    (campaign / "images.json").write_text(
        json.dumps({"r__r-0": "img@sha256:abc", "r__r-1": "pull_failed: x"})
    )
    queued: list[Job] = []

    def fake_pool(jobs: list[Job], worker: Any, *, max_workers: int) -> list[Any]:
        queued.extend(jobs)
        return []

    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", fake_pool)
    main(["gate", "--campaign", str(campaign)])
    assert [(job.kind, job.task_id, job.sample) for job in queued] == [("gate", "r__r-0", "all")]


def test_ladder_redo_reruns_finished_jobs_for_the_chosen_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path)
    for task_id in ("r__r-0", "r__r-1"):
        write_status(campaign / "jobs" / "gate" / task_id / "all", {"status": "gate_passed"})
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": "not_fit"})
    dispatched: list[list[str]] = []
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr(
        "gemma4_agent.traces.cli.run_pool",
        lambda jobs, worker, max_workers: dispatched.append([j.task_id for j in jobs]) or [],
    )
    main(["ladder", "--campaign", str(campaign)])
    main(["ladder", "--campaign", str(campaign), "--redo", "--instance-id", "r__r-1"])
    main(["ladder", "--campaign", str(campaign), "--redo"])
    assert [sorted(ids) for ids in dispatched] == [["r__r-1"], ["r__r-0", "r__r-1"]]


def finished_ladder_campaign(tmp_path: Path) -> Path:
    campaign = select_campaign(tmp_path)
    for task_id in ("r__r-0", "r__r-1"):
        write_status(campaign / "jobs" / "gate" / task_id / "all", {"status": "gate_passed"})
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": "not_fit"})
    return campaign


def test_an_interrupted_ladder_redo_resumes_with_a_plain_ladder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = finished_ladder_campaign(tmp_path)
    dispatched: list[list[Job]] = []

    def interrupted_pool(jobs: list[Job], worker: Any, *, max_workers: int) -> list[Any]:
        dispatched.append(jobs)
        return [write_status(jobs[0].directory, {"status": "accepted", "level": "L1"})]

    def resumed_pool(jobs: list[Job], worker: Any, *, max_workers: int) -> list[Any]:
        dispatched.append(jobs)
        return []

    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", interrupted_pool)
    main(["ladder", "--campaign", str(campaign), "--redo"])
    redone = dispatched[0][0].task_id
    (unfinished,) = {"r__r-0", "r__r-1"} - {redone}
    directory = campaign / "jobs" / "ladder" / unfinished
    assert read_status(directory / "all") is None
    assert read_status(directory / "all.attempt1") == {"status": "not_fit"}
    assert read_status(campaign / "jobs" / "ladder" / redone / "all") == {
        "status": "accepted",
        "level": "L1",
    }
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", resumed_pool)
    main(["ladder", "--campaign", str(campaign)])
    assert [job.task_id for job in dispatched[1]] == [unfinished]


def test_ladder_redo_archives_nothing_when_a_model_server_is_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = finished_ladder_campaign(tmp_path)
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: False)
    monkeypatch.setattr(
        "gemma4_agent.traces.cli.run_pool",
        lambda jobs, worker, max_workers: pytest.fail("must not run"),
    )
    with pytest.raises(SystemExit, match="unhealthy"):
        main(["ladder", "--campaign", str(campaign), "--redo"])
    for task_id in ("r__r-0", "r__r-1"):
        directory = campaign / "jobs" / "ladder" / task_id
        assert read_status(directory / "all") == {"status": "not_fit"}
        assert not (directory / "all.attempt1").exists()


def test_ladder_names_instance_ids_that_did_not_pass_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path)
    write_status(campaign / "jobs" / "gate" / "r__r-0" / "all", {"status": "gate_passed"})
    write_status(campaign / "jobs" / "gate" / "r__r-1" / "all", {"status": "gate_failed"})
    monkeypatch.setattr(
        "gemma4_agent.traces.cli.run_pool",
        lambda jobs, worker, max_workers: pytest.fail("must not run"),
    )
    arguments = ["ladder", "--campaign", str(campaign)]
    with pytest.raises(SystemExit) as raised:
        main(
            [
                *arguments,
                "--instance-id",
                "r__r-0",
                "--instance-id",
                "r__r-1",
                "--instance-id",
                "ghost",
            ]
        )
    assert "ghost" in str(raised.value)
    assert "r__r-1" in str(raised.value)
    assert "r__r-0" not in str(raised.value)


def accepted_campaign(
    tmp_path: Path, final_audit: Path, cost_after: dict[str, Any], test_patch: str = ""
) -> tuple[Path, Path]:
    """A campaign with one accepted task (r__r-0), one rejected task and a submission package."""
    campaign = select_campaign(tmp_path, test_patch=test_patch)
    (campaign / "images.json").write_text(
        json.dumps({"r__r-0": "img@sha256:abc", "r__r-1": "img@sha256:def"})
    )
    jobs = campaign / "jobs"
    accepted = {
        "status": "accepted",
        "level": "L2",
        "sample": "u1",
        "audit": str(final_audit),
        "cost_before": asdict(trace_cost([(1000, 100)], 1, 5.0)),
        "cost_after": cost_after,
    }
    write_status(jobs / "ladder" / "r__r-0" / "all", accepted)
    write_status(jobs / "ladder" / "r__r-1" / "all", {"status": "not_fit"})
    submission = tmp_path / "submission"
    (submission / "configs").mkdir(parents=True)
    (submission / "agent.yaml").write_text("name: agent\n")
    (submission / "configs" / "sampling.yaml").write_text("temperature: 0.6\ntop_p: 0.95\n")
    return campaign, submission


def test_export_writes_only_accepted_trajectories(
    tmp_path: Path, audit: Callable[[Path, list[dict[str, Any]]], None]
) -> None:
    final_audit = tmp_path / "final-audit"
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    audit(
        final_audit,
        [
            {
                "request": {"messages": [{"role": "user", "content": "task"}], "tools": tools},
                "message": {"role": "assistant", "content": "Done."},
            }
        ],
    )
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    campaign, submission = accepted_campaign(tmp_path, final_audit, cost)
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    lines = (campaign / "dataset.jsonl").read_text().splitlines()
    assert len(lines) == 1
    exported = json.loads(lines[0])
    assert exported["task_id"] == "r__r-0"
    assert exported["image_digest"] == "img@sha256:abc"
    assert exported["compression_level"] == "L2"
    assert exported["sample_id"] == "u1"
    assert exported["dataset_revision"] == "abc"
    package = campaign / "package-bounded"
    assert exported["package_sha256"] == package_digest(package)
    assert exported["package_sha256"] != package_digest(submission)
    assert yaml.safe_load((package / "eval_config.yaml").read_text())["evaluation"] == {
        "max_time_minutes": 6.0,
        "max_tool_calls": 40,
        "max_turns": 60,
        "timeout_seconds": 60,
    }
    assert yaml.safe_load((package / "configs" / "sampling.yaml").read_text())["temperature"] == 0.2
    assert exported["messages"][-1] == {"role": "assistant", "content": "Done."}
    assert exported["tools"] == tools
    assert (exported["row_kind"], exported["segment"], exported["loss_from"]) == ("agent", 0, 1)
    assert exported["summaries"] == 0
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    again = json.loads((campaign / "dataset.jsonl").read_text().splitlines()[0])
    assert again["package_sha256"] == exported["package_sha256"]
    (submission / "agent.yaml").write_text("name: changed\n")
    with pytest.raises(SystemExit, match="package-bounded"):
        main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    assert package_digest(package) == exported["package_sha256"]
    assert not (campaign / "package-bounded.tmp").exists()


def test_export_splits_a_compacted_trajectory_into_rows(tmp_path: Path, audit: AuditWriter) -> None:
    final_audit = tmp_path / "final-audit"
    summary = {"role": "assistant", "content": "S", "reasoning": "Name what was read."}
    write_compacted_audit(final_audit, audit, summary)
    cost = trace_cost([(1000, 100), (900, 50), (400, 80)], 2, 5.0, summaries=1)
    campaign, submission = accepted_campaign(tmp_path, final_audit, asdict(cost), TEST_PATCH)
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    rows = [json.loads(line) for line in (campaign / "dataset.jsonl").read_text().splitlines()]
    assert [(r["row_kind"], r["segment"]) for r in rows] == [
        ("agent", 0),
        ("summary", 0),
        ("agent", 1),
    ]
    for exported in rows:
        assert exported["task_id"] == "r__r-0"
        assert exported["l4_seconds_after"] == cost.l4_seconds
        assert exported["tool_calls"] == 2
        assert exported["turns"] == 2
        assert exported["summaries"] == 1
        assert exported["peak_prompt_tokens"] == 1000
    assert json.loads((campaign / "export_rejected.json").read_text()) == []


def write_compacted_audit(directory: Path, audit: AuditWriter, summary: dict[str, Any]) -> None:
    """An agent turn, one summarization request answered by `summary`, the closing reply."""
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    user = {"role": "user", "content": "task"}
    reply = {"role": "assistant", "content": "a"}
    audit(
        directory,
        [
            {"request": {"messages": [user], "tools": tools}, "message": reply},
            {
                "request": {"messages": [user, reply]},
                "kind": "official_compaction",
                "message": summary,
            },
            {
                "request": {"messages": [{"role": "user", "content": "S"}, reply], "tools": tools},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )


def test_export_rejects_a_trajectory_whose_summary_reasoning_names_a_hidden_test(
    tmp_path: Path, audit: AuditWriter, capsys: pytest.CaptureFixture[str]
) -> None:
    final_audit = tmp_path / "final-audit"
    summary = {"role": "assistant", "content": "S", "reasoning": "Keep test_flags_none in mind."}
    write_compacted_audit(final_audit, audit, summary)
    cost = trace_cost([(1000, 100), (900, 50), (400, 80)], 2, 5.0, summaries=1)
    campaign, submission = accepted_campaign(tmp_path, final_audit, asdict(cost), TEST_PATCH)
    capsys.readouterr()
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    assert (campaign / "dataset.jsonl").read_text() == ""
    assert json.loads((campaign / "export_rejected.json").read_text()) == [
        {"task_id": "r__r-0", "reason": "hidden_test_mention"}
    ]
    assert capsys.readouterr().out == "exported 0 rows from 0 trajectories; 1 rejected\n"


def test_export_names_the_trajectory_whose_rows_cannot_be_built(
    tmp_path: Path, audit: AuditWriter
) -> None:
    final_audit = tmp_path / "final-audit"
    system = {"role": "system", "content": "s"}
    user = {"role": "user", "content": "task"}
    reply = {"role": "assistant", "content": "a"}
    audit(
        final_audit,
        [
            {"request": {"messages": [system, user]}, "message": reply},
            {
                "request": {"messages": [user, reply]},
                "message": {"role": "assistant", "content": "Done."},
            },
        ],
    )
    cost = asdict(trace_cost([(1000, 100), (900, 50)], 1, 5.0))
    campaign, submission = accepted_campaign(tmp_path, final_audit, cost)
    with pytest.raises(ValueError, match="not one growing context") as raised:
        main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    assert str(raised.value).startswith(f"r__r-0 ({final_audit}): ")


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


def test_serve_passes_adapters_and_free_memory_fractions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: dict[str, Any] = {}

    def fake_serve(*args: Any, **kwargs: Any) -> None:
        served["args"] = args
        served["kwargs"] = kwargs

    monkeypatch.setattr(serving, "serve_forever", fake_serve)
    monkeypatch.setattr(serving, "gpu_memory", lambda gpus: {6: (64000, 81559), 7: (81000, 81559)})
    package = tmp_path / "package"
    main(
        [
            "serve",
            "--campaign",
            str(tmp_path / "campaign"),
            "--gpus",
            "6,7",
            "--adapters-from",
            str(package),
        ]
    )
    assert served["args"][2:4] == ([6, 7], 8600)
    assert served["kwargs"] == {"adapters_from": package, "memory": {6: 0.734, 7: 0.9}}


def test_serve_defaults_to_no_adapters_at_the_ceiling_on_an_empty_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: dict[str, Any] = {}
    monkeypatch.setattr(serving, "serve_forever", lambda *args, **kwargs: served.update(kwargs))
    monkeypatch.setattr(serving, "gpu_memory", lambda gpus: {6: (81000, 81559), 7: (81000, 81559)})
    main(["serve", "--campaign", str(tmp_path / "campaign")])
    assert served == {"adapters_from": None, "memory": {6: 0.9, 7: 0.9}}


HINT = "The attempt changes the wrong place and never handles the case of missing keys."


def pass_gate(campaign: Path, *task_ids: str) -> None:
    for task_id in task_ids:
        write_status(campaign / "jobs" / "gate" / task_id / "all", {"status": "gate_passed"})


def queue_into(queued: list[Job], status: str) -> Callable[..., list[dict[str, str]]]:
    def fake_pool(jobs: list[Job], worker: Any, *, max_workers: int) -> list[dict[str, str]]:
        queued.extend(jobs)
        return [{"status": status} for _ in jobs]

    return fake_pool


def test_hints_queues_the_gate_passed_tasks_without_any_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=5)
    pass_gate(campaign, "r__r-0", "r__r-1", "r__r-3", "r__r-4")
    ladders = {"r__r-0": "no_success", "r__r-1": "accepted", "r__r-2": "no_success"}
    ladders |= {"r__r-3": "no_success", "r__r-4": "not_fit"}
    for task_id, status in ladders.items():
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": status})
    queued: list[Job] = []
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", queue_into(queued, "hints_done"))
    main(["hints", "--campaign", str(campaign), "--ports", "8600,8601"])
    assert [(job.kind, job.task_id, job.sample, job.port) for job in queued] == [
        ("hints", "r__r-0", "all", 8600),
        ("hints", "r__r-3", "all", 8601),
    ]


def test_hints_stops_when_a_model_server_is_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=1)
    pass_gate(campaign, "r__r-0")
    write_status(campaign / "jobs" / "ladder" / "r__r-0" / "all", {"status": "no_success"})
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: port != 8601)
    with pytest.raises(SystemExit, match="8601"):
        main(["hints", "--campaign", str(campaign), "--ports", "8600,8601"])


def test_hints_reruns_errors_only_with_retry_errors_and_skips_finished_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=3)
    pass_gate(campaign, "r__r-0", "r__r-1", "r__r-2")
    for task_id in ("r__r-0", "r__r-1", "r__r-2"):
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": "no_success"})
    done = {"status": "hints_done", "records": []}
    write_status(campaign / "jobs" / "hints" / "r__r-0" / "all", done)
    write_status(campaign / "jobs" / "hints" / "r__r-1" / "all", {"status": "hints_error"})
    queued: list[Job] = []
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", queue_into(queued, "hints_done"))
    main(["hints", "--campaign", str(campaign)])
    assert [job.task_id for job in queued] == ["r__r-2"]
    queued.clear()
    main(["hints", "--campaign", str(campaign), "--retry-errors"])
    assert sorted(job.task_id for job in queued) == ["r__r-1", "r__r-2"]


def test_hints_writes_hints_jsonl_from_every_finished_hints_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=3)
    pass_gate(campaign, "r__r-0", "r__r-1", "r__r-2")
    for task_id in ("r__r-0", "r__r-1", "r__r-2"):
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": "no_success"})
    done = [asdict(HintRecord("r__r-0", "h1", HINT, 1, ()))]
    done.append(asdict(HintRecord("r__r-0", "h2", None, 3, (("too_long",),) * 3)))
    write_status(
        campaign / "jobs" / "hints" / "r__r-0" / "all", {"status": "hints_done", "records": done}
    )
    write_status(campaign / "jobs" / "hints" / "r__r-1" / "all", {"status": "hints_error"})

    def fake_pool(jobs: list[Job], worker: Any, *, max_workers: int) -> list[dict[str, str]]:
        for job in jobs:
            records = [asdict(HintRecord(job.task_id, "h3", HINT + " More.", 2, (("empty",),)))]
            write_status(job.directory, {"status": "hints_done", "records": records})
        return [{"status": "hints_done"} for _ in jobs]

    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", fake_pool)
    main(["hints", "--campaign", str(campaign)])
    assert read_hints(campaign) == {
        "r__r-0": {"h1": HINT, "h2": None},
        "r__r-2": {"h3": HINT + " More."},
    }
    lines = [json.loads(line) for line in (campaign / "hints.jsonl").read_text().splitlines()]
    assert {
        "instance_id": "r__r-0",
        "level": "h2",
        "hint": None,
        "attempts": 3,
        "rejections": [["too_long"], ["too_long"], ["too_long"]],
    } in lines
    assert len(lines) == 3


def hinted_campaign(tmp_path: Path) -> Path:
    campaign = select_campaign(tmp_path, count=3)
    pass_gate(campaign, "r__r-0", "r__r-1", "r__r-2")
    records = [HintRecord("r__r-0", level, hint, 1, ()) for level, hint in (("h1", HINT),)]
    records += [HintRecord("r__r-0", "h2", None, 3, ()), HintRecord("r__r-0", "h3", HINT, 1, ())]
    records += [HintRecord("r__r-1", level, None, 3, ()) for level in ("h1", "h2", "h3")]
    write_hints_file(campaign / "hints.jsonl", records)
    return campaign


def test_hinted_rollouts_queue_only_the_samples_of_levels_with_a_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = hinted_campaign(tmp_path)
    queued: list[Job] = []
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", queue_into(queued, "rollout_done"))
    main(["rollout", "--hinted", "--campaign", str(campaign), "--ports", "8600,8601"])
    assert [(job.kind, job.task_id, job.sample, job.port) for job in queued] == [
        ("rollout", "r__r-0", "h1a", 8600),
        ("rollout", "r__r-0", "h1b", 8601),
        ("rollout", "r__r-0", "h3a", 8600),
        ("rollout", "r__r-0", "h3b", 8601),
    ]
    assert not (campaign / "rollout_samples.json").exists()


def test_hinted_rollouts_resume_and_skip_tasks_that_did_not_pass_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = hinted_campaign(tmp_path)
    write_status(campaign / "jobs" / "rollout" / "r__r-0" / "h1a", {"status": "rollout_done"})
    write_status(campaign / "jobs" / "rollout" / "r__r-0" / "h1b", {"status": "rollout_error"})
    queued: list[Job] = []
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", queue_into(queued, "rollout_done"))
    main(["rollout", "--hinted", "--campaign", str(campaign)])
    assert [job.sample for job in queued] == ["h3a", "h3b"]
    queued.clear()
    main(["rollout", "--hinted", "--campaign", str(campaign), "--retry-errors"])
    assert [job.sample for job in queued] == ["h1b", "h3a", "h3b"]
    write_status(campaign / "jobs" / "gate" / "r__r-0" / "all", {"status": "gate_failed"})
    queued.clear()
    main(["rollout", "--hinted", "--campaign", str(campaign), "--retry-errors"])
    assert queued == []


def test_hinted_rollouts_need_healthy_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = hinted_campaign(tmp_path)
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: False)
    with pytest.raises(SystemExit, match="unhealthy"):
        main(["rollout", "--hinted", "--campaign", str(campaign)])


def test_ladder_hinted_restricts_a_redo_to_tasks_with_hinted_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    campaign = select_campaign(tmp_path, count=3)
    pass_gate(campaign, "r__r-0", "r__r-1", "r__r-2")
    for task_id in ("r__r-0", "r__r-1", "r__r-2"):
        write_status(campaign / "jobs" / "ladder" / task_id / "all", {"status": "no_success"})
    write_status(campaign / "jobs" / "rollout" / "r__r-1" / "h2a", {"status": "rollout_done"})
    write_status(campaign / "jobs" / "rollout" / "r__r-1" / "u1", {"status": "rollout_done"})
    write_status(campaign / "jobs" / "rollout" / "r__r-2" / "u1", {"status": "rollout_done"})
    queued: list[Job] = []
    monkeypatch.setattr("gemma4_agent.traces.cli.server_healthy", lambda port: True)
    monkeypatch.setattr("gemma4_agent.traces.cli.run_pool", queue_into(queued, "no_success"))
    main(["ladder", "--campaign", str(campaign), "--hinted"])
    assert queued == []
    main(["ladder", "--campaign", str(campaign), "--hinted", "--redo"])
    assert [job.task_id for job in queued] == ["r__r-1"]
    queued.clear()
    main(["ladder", "--campaign", str(campaign), "--redo"])
    assert sorted(job.task_id for job in queued) == ["r__r-0", "r__r-1", "r__r-2"]


def hinted_acceptance(tmp_path: Path, audit: AuditWriter, user_text: str) -> tuple[Path, Path]:
    """An accepted hinted trajectory (sample h1a) whose first message is `user_text`."""
    final_audit = tmp_path / "final-audit"
    audit(
        final_audit,
        [
            {
                "request": {"messages": [{"role": "user", "content": user_text}]},
                "message": {"role": "assistant", "content": "Done."},
            }
        ],
    )
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    campaign, submission = accepted_campaign(tmp_path, final_audit, cost)
    ladder = campaign / "jobs" / "ladder" / "r__r-0" / "all"
    status = read_status(ladder) or {}
    write_status(ladder, {**status, "sample": "h1a", "hint_level": "h1"})
    write_status(
        campaign / "jobs" / "rollout" / "r__r-0" / "h1a",
        {"status": "rollout_done", "hint_level": "h1", "hint": HINT},
    )
    return campaign, submission


def test_export_keeps_a_hint_free_hinted_trajectory_with_its_hinted_sample_id(
    tmp_path: Path, audit: AuditWriter
) -> None:
    campaign, submission = hinted_acceptance(tmp_path, audit, "Fix the issue.")
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    (line,) = (campaign / "dataset.jsonl").read_text().splitlines()
    assert json.loads(line)["sample_id"] == "h1a"
    assert json.loads((campaign / "export_rejected.json").read_text()) == []


def test_export_refuses_rows_that_contain_the_hint_the_source_run_was_given(
    tmp_path: Path, audit: AuditWriter
) -> None:
    prompt = "Fix the issue.\n\n## Hints:\n" + HINT.replace(" ", "  ")
    campaign, submission = hinted_acceptance(tmp_path, audit, prompt)
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    assert (campaign / "dataset.jsonl").read_text() == ""
    assert json.loads((campaign / "export_rejected.json").read_text()) == [
        {"task_id": "r__r-0", "reason": "hint_in_rows"}
    ]


def test_export_refuses_a_hinted_trajectory_whose_hint_is_unknown(
    tmp_path: Path, audit: AuditWriter
) -> None:
    campaign, submission = hinted_acceptance(tmp_path, audit, "Fix the issue.")
    write_status(campaign / "jobs" / "rollout" / "r__r-0" / "h1a", {"status": "rollout_done"})
    main(["export", "--campaign", str(campaign), "--submission", str(submission)])
    assert json.loads((campaign / "export_rejected.json").read_text()) == [
        {"task_id": "r__r-0", "reason": "hint_unknown"}
    ]


def hinted_report_campaign(tmp_path: Path, audit: AuditWriter) -> Path:
    """r0 accepted through h1, r1 hinted but not fit, r2 unsolved, r3 solved without hints."""
    campaign = select_campaign(tmp_path, count=4)
    jobs = campaign / "jobs"
    cost = asdict(trace_cost([(1000, 100)], 1, 5.0))
    pass_gate(campaign, "r__r-0", "r__r-1", "r__r-2", "r__r-3")
    runs = {"r__r-0": ("h1a", True), "r__r-1": ("h2a", True), "r__r-2": ("h1a", False)}
    for task_id, (sample, resolved) in runs.items():
        write_status(
            jobs / "rollout" / task_id / "bounded",
            {"status": "rollout_done", "resolved": False, "cost": cost},
        )
        write_status(
            jobs / "rollout" / task_id / "u1",
            {"status": "rollout_done", "resolved": False, "cost": cost},
        )
        write_status(
            jobs / "rollout" / task_id / sample,
            {"status": "rollout_done", "resolved": resolved, "cost": cost, "hint": HINT},
        )
    write_status(
        jobs / "rollout" / "r__r-3" / "bounded",
        {"status": "rollout_done", "resolved": True, "cost": cost},
    )
    write_status(
        jobs / "rollout" / "r__r-3" / "u1",
        {"status": "rollout_done", "resolved": False, "cost": cost},
    )
    leak = ["hint_leak_token:step0:flush_buffer"]
    two_leaks = ["hint_leak_token:step1:a", "hint_leak_reference:step1"]
    accepted = {
        "status": "accepted",
        "level": "L1",
        "sample": "h1a",
        "hint_level": "h1",
        "audit": str(tmp_path / "missing"),
        "cost_before": cost,
        "cost_after": cost,
        "attempts": [{"sample": "h1a", "level": "L0", "reasons": leak}],
    }
    not_fit = {
        "status": "not_fit",
        "sample": "h2a",
        "hint_level": "h2",
        "attempts": [
            {"sample": "h2a", "level": "L0", "reasons": leak},
            {"sample": "h2a", "level": "L1", "reasons": two_leaks},
            {"sample": "h2a", "level": "L2", "reasons": ["verify_failed"]},
        ],
    }
    native = {"status": "accepted", "level": "native", "cost_before": cost, "cost_after": cost}
    for task_id, record in (
        ("r__r-0", accepted),
        ("r__r-1", not_fit),
        ("r__r-2", {"status": "no_success"}),
        ("r__r-3", native),
    ):
        write_status(jobs / "ladder" / task_id / "all", record)
    records = [HintRecord("r__r-0", "h1", HINT, 1, ()), HintRecord("r__r-0", "h2", HINT, 2, ())]
    records += [HintRecord("r__r-0", "h3", None, 3, ()), HintRecord("r__r-1", "h1", None, 3, ())]
    records += [HintRecord("r__r-1", "h2", HINT, 1, ()), HintRecord("r__r-1", "h3", HINT, 1, ())]
    records += [HintRecord("r__r-2", "h1", HINT, 1, ()), HintRecord("r__r-2", "h2", None, 3, ())]
    records += [HintRecord("r__r-2", "h3", None, 3, ())]
    write_hints_file(campaign / "hints.jsonl", records)
    rows = [("h1a", "agent"), ("h1a", "summary"), ("bounded", "agent")]
    (campaign / "dataset.jsonl").write_text(
        "".join(json.dumps({"sample_id": s, "row_kind": k}) + "\n" for s, k in rows)
    )
    return campaign


def test_report_keeps_hinted_runs_out_of_headroom_and_the_main_funnel(
    tmp_path: Path, audit: AuditWriter
) -> None:
    report = build_report(hinted_report_campaign(tmp_path, audit))
    assert report["headroom"] == {
        "tasks": 4,
        "bounded_solve_rate": 0.25,
        "unbounded_pass_at_1": 0.0,
        "unbounded_pass_at_k": 0.0,
    }
    assert report["funnel"] == {
        "accepted": 1,
        "hinted_accepted": 1,
        "hinted_not_fit": 1,
        "no_success": 1,
    }
    assert (report["accepted"], report["solvable"]) == (1, 1)
    assert report["levels"] == {"native": 1}
    assert report["costs"]["l4_seconds"]["accepted_after"]["count"] == 1
    assert report["costs"]["l4_seconds"]["unbounded_solved"]["count"] == 0
    assert report["compaction"]["agent_rows"] == 1
    assert report["compaction"]["summary_rows"] == 0
    assert report["examples"] == []


def test_report_hinted_funnel_counts_hints_resolutions_acceptances_and_leakage(
    tmp_path: Path, audit: AuditWriter
) -> None:
    hinted = build_report(hinted_report_campaign(tmp_path, audit))["hinted"]
    assert hinted == {
        "tasks": 3,
        "valid_hints": {"h1": 2, "h2": 2, "h3": 1},
        "skipped_levels": {"h1": 1, "h2": 1, "h3": 2},
        "resolved": {"h1": 1, "h2": 1, "h3": 0},
        "accepted": 1,
        "accepted_by_level": {"h1": 1, "h2": 0, "h3": 0},
        "leakage_rejected_attempts": 3,
        "leakage_rejected_tasks": 2,
        "accepted_rows": {"h1": 2, "h2": 0, "h3": 0},
    }


def test_report_has_no_hinted_funnel_before_the_hints_stage(tmp_path: Path) -> None:
    campaign = select_campaign(tmp_path, count=1)
    assert build_report(campaign)["hinted"] is None
    main(["report", "--campaign", str(campaign)])
    assert "Hinted funnel" not in (campaign / "report.md").read_text()


def test_the_written_report_shows_the_hinted_funnel(tmp_path: Path, audit: AuditWriter) -> None:
    campaign = hinted_report_campaign(tmp_path, audit)
    main(["report", "--campaign", str(campaign)])
    markdown = (campaign / "report.md").read_text()
    assert "## Hinted funnel" in markdown
    assert json.loads((campaign / "metrics.json").read_text())["hinted"]["accepted"] == 1
