import argparse
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from gemma4_agent.traces.compress import names_hidden_tests
from gemma4_agent.traces.cost import TraceCost
from gemma4_agent.traces.export import (
    conversation_rows,
    export_row,
    package_digest,
    row_text,
    trained_text,
)
from gemma4_agent.traces.harness import BOUNDED, MODEL_ALIAS, write_submission
from gemma4_agent.traces.hints import (
    HINT_LEVELS,
    HINTS_FILE,
    HintRecord,
    hint_level,
    hinted_samples,
    is_hinted,
    read_hints,
    write_hints_file,
)
from gemma4_agent.traces.jobs import (
    ROLLOUT_SAMPLES,
    SERVER_KINDS,
    Job,
    archive_previous_attempt,
    read_status,
    rollout_samples,
    run_job,
    server_healthy,
    unbounded_samples,
)
from gemma4_agent.traces.pool import pending, run_pool
from gemma4_agent.traces.report import (
    distribution,
    funnel,
    headroom,
    render_markdown,
    scale_decision,
)
from gemma4_agent.traces.tasks import (
    SAMPLE_SALT,
    campaign_repositories,
    excluded_repositories,
    load_rows,
    read_tasks,
    select_tasks,
    write_tasks,
)
from gemma4_agent.traces.teacher import render_teacher, teacher_report
from gemma4_agent.traces.trajectory import load_trajectory
from scripts import ROOT

DEFAULT_SUBMISSION = ROOT / "experiments/2026-10-10_331_baseline-control360-cv2/config/submission"
DEFAULT_MANIFEST = ROOT / "experiments/_splits/cv_v2/manifest.json"
DEFAULT_CUDA_COMPAT = "~/cuda-compat-129/root/usr/local/cuda-12.9/compat"
SOURCE_DATASET = "nebius/SWE-rebench-V2"
COST_METRICS = ("l4_seconds", "tool_calls", "output_tokens")
COST_SETS = ("bounded", "unbounded_solved", "accepted_before", "accepted_after")
BOUNDED_PACKAGE = "package-bounded"
EXAMPLE_COUNT = 3


def _write_json(path: Path, data: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def _read_images(campaign: Path) -> dict[str, str]:
    path = campaign / "images.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _pull_failed(value: str) -> bool:
    return value.startswith("pull_failed")


def _ports(text: str) -> list[int]:
    return [int(port) for port in text.split(",") if port]


def _status(campaign: Path, kind: str, task_id: str, sample: str = "all") -> dict[str, Any] | None:
    return read_status(campaign / "jobs" / kind / task_id / sample)


def _passed_gate(campaign: Path) -> list[str]:
    return [
        task_id
        for task_id in read_tasks(campaign / "tasks.jsonl")
        if (_status(campaign, "gate", task_id) or {}).get("status") == "gate_passed"
    ]


def _dispatch(args: argparse.Namespace, kind: str, targets: list[tuple[str, str]]) -> None:
    ports = _ports(args.ports)
    jobs = [
        Job(kind, task_id, sample, ports[index % len(ports)], args.campaign, args.submission)
        for index, (task_id, sample) in enumerate(targets)
    ]
    redo = getattr(args, "redo", False)
    todo = list(jobs) if redo else pending(jobs, retry_errors=args.retry_errors)
    print(f"{kind}: {len(todo)} of {len(jobs)} jobs pending", flush=True)
    if not todo:
        return
    if kind in SERVER_KINDS:
        for port in ports:
            if not server_healthy(port):
                raise SystemExit(f"Model server on port {port} is unhealthy; campaign stopped")
    if redo:
        # Archive every selected job now, so an interrupted redo resumes with a plain run.
        for job in todo:
            archive_previous_attempt(job.directory)
    results = run_pool(todo, run_job, max_workers=args.workers)
    print(json.dumps(funnel([str(result.get("status")) for result in results])), flush=True)


def command_select(args: argparse.Namespace) -> None:
    rows = load_rows(args.rows)
    earlier = [path.resolve() for path in args.exclude_campaign]
    names = frozenset().union(*(campaign_repositories(path / "tasks.jsonl") for path in earlier))
    tasks, counts = select_tasks(
        rows,
        excluded_repositories(args.cv2_manifest),
        size=args.size,
        per_repo=args.per_repo,
        only=frozenset(args.instance_id),
        salt=args.salt,
        excluded_names=names,
    )
    args.campaign.mkdir(parents=True, exist_ok=True)
    write_tasks(args.campaign / "tasks.jsonl", tasks)
    _write_json(args.campaign / "selection_funnel.json", counts)
    source = {
        "dataset": SOURCE_DATASET,
        "revision": args.revision,
        "rows": str(args.rows),
        "salt": args.salt,
        "per_repo": args.per_repo,
        "excluded_campaigns": [str(path) for path in earlier],
    }
    _write_json(args.campaign / "source.json", source)
    print(json.dumps(counts), flush=True)


def _local_digest(image: str) -> str | None:
    inspected = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", image],
        capture_output=True,
        text=True,
        check=False,
    )
    digest = inspected.stdout.strip()
    return digest if inspected.returncode == 0 and digest else None


def command_pull(args: argparse.Namespace) -> None:
    path = args.campaign / "images.json"
    images = _read_images(args.campaign)
    for task in read_tasks(args.campaign / "tasks.jsonl").values():
        if task.instance_id in images and not _pull_failed(images[task.instance_id]):
            continue
        digest = _local_digest(task.image_name)
        if digest is None:
            pulled = subprocess.run(
                ["docker", "pull", "-q", task.image_name],
                capture_output=True,
                text=True,
                check=False,
            )
            if pulled.returncode == 0:
                digest = _local_digest(task.image_name) or "pull_failed: no digest"
            elif "toomanyrequests" in pulled.stderr:
                print("Docker Hub pull limit reached; rerun later to continue", flush=True)
                break
            else:
                digest = "pull_failed: " + pulled.stderr.strip()[-200:]
        images[task.instance_id] = digest
        _write_json(path, images)
    _write_json(path, images)
    print(f"{sum(not _pull_failed(v) for v in images.values())} images available", flush=True)


def command_serve(args: argparse.Namespace) -> None:
    from gemma4_agent.traces import serving

    gpus = [int(gpu) for gpu in args.gpus.split(",")]
    memory = {
        gpu: serving.memory_fraction(*values) for gpu, values in serving.gpu_memory(gpus).items()
    }
    serving.serve_forever(
        ROOT,
        args.campaign / "serving",
        gpus,
        args.base_port,
        Path(args.cuda_compat).expanduser() if args.cuda_compat else None,
        adapters_from=args.adapters_from,
        memory=memory,
    )


def command_gate(args: argparse.Namespace) -> None:
    images = _read_images(args.campaign)
    targets = [
        (task_id, "all")
        for task_id in read_tasks(args.campaign / "tasks.jsonl")
        if not _pull_failed(images.get(task_id, "pull_failed"))
    ]
    _dispatch(args, "gate", targets)


def _finished_hints(campaign: Path) -> list[HintRecord]:
    """The records of every task whose hints job finished, in task order."""
    records: list[HintRecord] = []
    for task_id in read_tasks(campaign / "tasks.jsonl"):
        status = _status(campaign, "hints", task_id)
        if status and status.get("status") == "hints_done":
            records += [HintRecord.from_json(item) for item in status["records"]]
    return records


def command_hints(args: argparse.Namespace) -> None:
    unsolved = [
        task_id
        for task_id in _passed_gate(args.campaign)
        if (_status(args.campaign, "ladder", task_id) or {}).get("status") == "no_success"
    ]
    _dispatch(args, "hints", [(task_id, "all") for task_id in unsolved])
    records = _finished_hints(args.campaign)
    write_hints_file(args.campaign / HINTS_FILE, records)
    summary = {
        "tasks": len({record.instance_id for record in records}),
        "valid": {
            level: sum(r.level == level and r.hint is not None for r in records)
            for level in HINT_LEVELS
        },
        "skipped": {
            level: sum(r.level == level and r.hint is None for r in records)
            for level in HINT_LEVELS
        },
    }
    print(json.dumps(summary), flush=True)


def command_rollout(args: argparse.Namespace) -> None:
    if args.hinted:
        hints = read_hints(args.campaign)
        _dispatch(
            args,
            "rollout",
            [
                (task_id, sample)
                for task_id in _passed_gate(args.campaign)
                for sample in hinted_samples(hints.get(task_id, {}))
            ],
        )
        return
    recorded = max(args.unbounded_samples, unbounded_samples(args.campaign) or 0)
    _write_json(args.campaign / ROLLOUT_SAMPLES, {"unbounded_samples": recorded})
    samples = rollout_samples(args.unbounded_samples, bounded=not args.no_bounded)
    _dispatch(
        args,
        "rollout",
        [(task_id, sample) for task_id in _passed_gate(args.campaign) for sample in samples],
    )


def _has_hinted_rollouts(campaign: Path, task_id: str) -> bool:
    root = campaign / "jobs" / "rollout" / task_id
    return root.is_dir() and any(is_hinted(directory.name) for directory in root.iterdir())


def command_ladder(args: argparse.Namespace) -> None:
    passed = _passed_gate(args.campaign)
    chosen = set(args.instance_id)
    if unknown := sorted(chosen - set(passed)):
        raise SystemExit(f"Not gate-passed tasks of this campaign: {', '.join(unknown)}")
    targets = [
        (task_id, "all")
        for task_id in passed
        if (not chosen or task_id in chosen)
        and (not args.hinted or _has_hinted_rollouts(args.campaign, task_id))
    ]
    _dispatch(args, "ladder", targets)


def _bounded_package_digest(campaign: Path, submission: Path) -> str:
    """Digest of the bounded profile of --submission; it must match the campaign's recorded copy."""
    package = campaign / BOUNDED_PACKAGE
    fresh = package.with_name(package.name + ".tmp")
    shutil.rmtree(fresh, ignore_errors=True)
    write_submission(submission, fresh, BOUNDED)
    digest = package_digest(fresh)
    if not package.is_dir():
        os.replace(fresh, package)
        return digest
    shutil.rmtree(fresh)
    if package_digest(package) != digest:
        raise SystemExit(
            f"{package} differs from the bounded profile of {submission}; "
            "export with the package the campaign used, or remove the directory"
        )
    return digest


def _hint_problem(campaign: Path, task_id: str, status: dict[str, Any], parts: list[Any]) -> str:
    """Why a hinted trajectory cannot be exported, or an empty string.

    Replays never receive the hint, so its text in a row means a wiring fault.
    """
    sample = str(status.get("sample", ""))
    if not is_hinted(sample):
        return ""
    run = read_status(campaign / "jobs" / "rollout" / task_id / sample) or {}
    if not run.get("hint"):
        return "hint_unknown"
    flat = " ".join(str(run["hint"]).split())
    return "hint_in_rows" if any(flat in " ".join(row_text(p).split()) for p in parts) else ""


def command_export(args: argparse.Namespace) -> None:
    source = json.loads((args.campaign / "source.json").read_text())
    images = json.loads((args.campaign / "images.json").read_text())
    package = _bounded_package_digest(args.campaign, args.submission)
    rows = []
    rejected: list[dict[str, str]] = []
    trajectories = 0
    for task_id, task in read_tasks(args.campaign / "tasks.jsonl").items():
        status = _status(args.campaign, "ladder", task_id)
        if not status or status.get("status") != "accepted":
            continue
        audit = Path(status["audit"])
        try:
            parts = conversation_rows(audit)
        except ValueError as error:
            raise ValueError(f"{task_id} ({audit}): {error}") from error
        # Independent of acceptance: no text a row trains on may name a hidden test.
        if any(names_hidden_tests(trained_text(part), task.test_patch) for part in parts):
            rejected.append({"task_id": task_id, "reason": "hidden_test_mention"})
            continue
        if problem := _hint_problem(args.campaign, task_id, status, parts):
            rejected.append({"task_id": task_id, "reason": problem})
            continue
        trajectories += 1
        before, after = TraceCost(**status["cost_before"]), TraceCost(**status["cost_after"])
        for part in parts:
            rows.append(
                export_row(
                    task_id=task_id,
                    source_dataset=SOURCE_DATASET,
                    dataset_revision=source["revision"],
                    image_digest=images[task_id],
                    package_sha256=package,
                    teacher=MODEL_ALIAS,
                    sample_id=status["sample"],
                    compression_level=status["level"],
                    row_kind=part["row_kind"],
                    segment=part["segment"],
                    loss_from=part["loss_from"],
                    messages=part["messages"],
                    tools=part["tools"],
                    l4_seconds_before=before.l4_seconds,
                    l4_seconds_after=after.l4_seconds,
                    tool_calls=after.tool_calls,
                    turns=after.turns,
                    summaries=after.summaries,
                    peak_prompt_tokens=after.peak_prompt_tokens,
                )
            )
    (args.campaign / "dataset.jsonl").write_text("".join(json.dumps(item) + "\n" for item in rows))
    _write_json(args.campaign / "export_rejected.json", rejected)
    print(
        f"exported {len(rows)} rows from {trajectories} trajectories; {len(rejected)} rejected",
        flush=True,
    )


def _tool_names(audit: Path | None, task_id: str, label: str) -> list[str]:
    if audit is None:
        return []
    try:
        return list(load_trajectory(audit, task_id, label).tool_names)
    except (OSError, KeyError, ValueError):
        return []


def _cost_summary(cost: TraceCost, tools: list[str]) -> dict[str, Any]:
    return {
        "l4_seconds": cost.l4_seconds,
        "tool_calls": cost.tool_calls,
        "turns": cost.turns,
        "output_tokens": cost.output_tokens,
        "tools": tools,
    }


def _examples(campaign: Path, accepted: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    compressed = {
        task_id: (status, TraceCost(**status["cost_before"]), TraceCost(**status["cost_after"]))
        for task_id, status in accepted.items()
        if status["level"] != "native"
    }
    largest = sorted(
        compressed,
        key=lambda item: (compressed[item][2].l4_seconds - compressed[item][1].l4_seconds, item),
    )[:EXAMPLE_COUNT]
    examples = []
    for task_id in largest:
        status, before, after = compressed[task_id]
        sample = status.get("sample")
        source = campaign / "jobs" / "rollout" / task_id / sample / "audit" if sample else None
        target = Path(status["audit"]) if status.get("audit") else None
        examples.append(
            {
                "task_id": task_id,
                "level": status["level"],
                "before": _cost_summary(before, _tool_names(source, task_id, "before")),
                "after": _cost_summary(after, _tool_names(target, task_id, "after")),
            }
        )
    return examples


def _hinted_source(ladder: dict[str, Any] | None) -> bool:
    return ladder is not None and is_hinted(str(ladder.get("sample", "")))


def _outcome(
    gate: dict[str, Any] | None,
    ladder: dict[str, Any] | None,
    image: str | None,
    rollout_failed: bool,
) -> str:
    """The furthest stage a task reached, or the error that stopped it.

    A ladder result that came from a hinted run is named apart (`hinted_accepted`), so tasks
    Gemma solved only with a hint never count as solved.
    """
    if gate is None or gate["status"] != "gate_passed":
        if image is not None and _pull_failed(image):
            return "pull_failed"
        return gate["status"] if gate else "pending"
    incomplete = ladder is not None and ladder.get("error") == "rollouts_incomplete"
    if rollout_failed or incomplete:
        return "rollout_error"
    if ladder is None:
        return "pending"
    return ("hinted_" if _hinted_source(ladder) else "") + ladder["status"]


def _leaked(ladder: dict[str, Any]) -> int:
    """Replay attempts of a ladder result that the leakage check rejected."""
    return sum(
        any(reason.startswith("hint_leak") for reason in attempt["reasons"])
        for attempt in ladder.get("attempts", [])
    )


def hinted_funnel(
    campaign: Path,
    resolved: dict[str, dict[str, bool]],
    ladders: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Hints per level, resolved tasks, acceptances, leakage rejections and exported rows."""
    hints = read_hints(campaign)
    if not hints:
        return None
    accepted = {
        task_id: ladder for task_id, ladder in ladders.items() if ladder["status"] == "accepted"
    }
    return {
        "tasks": len(hints),
        "valid_hints": {
            level: sum(bool(levels.get(level)) for levels in hints.values())
            for level in HINT_LEVELS
        },
        "skipped_levels": {
            level: sum(level in levels and not levels[level] for levels in hints.values())
            for level in HINT_LEVELS
        },
        "resolved": {
            level: sum(
                any(ok and hint_level(sample) == level for sample, ok in runs.items())
                for runs in resolved.values()
            )
            for level in HINT_LEVELS
        },
        "accepted": len(accepted),
        "accepted_by_level": {
            level: sum(hint_level(item["sample"]) == level for item in accepted.values())
            for level in HINT_LEVELS
        },
        "leakage_rejected_attempts": sum(_leaked(ladder) for ladder in ladders.values()),
        "leakage_rejected_tasks": sum(bool(_leaked(ladder)) for ladder in ladders.values()),
        "accepted_rows": {
            level: sum(hint_level(row["sample_id"]) == level for row in rows)
            for level in HINT_LEVELS
        },
    }


def build_report(campaign: Path) -> dict[str, Any]:
    images = _read_images(campaign)
    final: list[str] = []
    bounded: dict[str, bool] = {}
    unbounded: dict[str, list[bool]] = {}
    hinted_resolved: dict[str, dict[str, bool]] = {}
    hinted_ladders: dict[str, dict[str, Any]] = {}
    costs: dict[str, list[TraceCost]] = {name: [] for name in COST_SETS}
    levels: dict[str, int] = {}
    accepted_ladders: dict[str, dict[str, Any]] = {}
    for task_id in read_tasks(campaign / "tasks.jsonl"):
        rollout_failed = False
        rollout_root = campaign / "jobs" / "rollout" / task_id
        for directory in sorted(rollout_root.iterdir()) if rollout_root.is_dir() else []:
            run = read_status(directory) if "." not in directory.name else None
            if not run:
                continue
            if is_hinted(directory.name):
                # Hinted runs never count as bounded or unbounded runs, in headroom or in cost.
                if run.get("status") == "rollout_done":
                    hinted_resolved.setdefault(task_id, {})[directory.name] = bool(run["resolved"])
                continue
            if str(run.get("status")).endswith("_error"):
                rollout_failed = True
            if run.get("status") != "rollout_done":
                continue
            cost = TraceCost(**run["cost"])
            if directory.name == "bounded":
                bounded[task_id] = bool(run["resolved"])
                costs["bounded"].append(cost)
            else:
                unbounded.setdefault(task_id, []).append(bool(run["resolved"]))
                if run["resolved"]:
                    costs["unbounded_solved"].append(cost)
        gate = _status(campaign, "gate", task_id)
        ladder = _status(campaign, "ladder", task_id)
        final.append(_outcome(gate, ladder, images.get(task_id), rollout_failed))
        if _hinted_source(ladder):
            hinted_ladders[task_id] = ladder or {}
        elif ladder is not None and ladder["status"] == "accepted":
            accepted_ladders[task_id] = ladder
            levels[ladder["level"]] = levels.get(ladder["level"], 0) + 1
            costs["accepted_before"].append(TraceCost(**ladder["cost_before"]))
            costs["accepted_after"].append(TraceCost(**ladder["cost_after"]))
    head = headroom(bounded, unbounded)
    solvable = sum(
        bounded.get(i, False) or any(unbounded.get(i, [])) for i in set(bounded) | set(unbounded)
    )
    accepted = sum(levels.values())
    compacted_costs = [cost for cost in costs["accepted_after"] if cost.summaries]
    dataset = campaign / "dataset.jsonl"
    rows = [
        json.loads(line)
        for line in (dataset.read_text().splitlines() if dataset.is_file() else [])
        if line.strip()
    ]
    hinted_rows = [row for row in rows if is_hinted(str(row.get("sample_id", "")))]
    kinds = Counter(
        row.get("row_kind", "agent") for row in rows if not is_hinted(str(row.get("sample_id", "")))
    )
    funnel_path = campaign / "selection_funnel.json"
    return {
        "selection": json.loads(funnel_path.read_text()) if funnel_path.is_file() else {},
        "funnel": funnel(final),
        "headroom": head,
        "unbounded_samples": unbounded_samples(campaign),
        "costs": {
            metric: {
                name: distribution([float(getattr(cost, metric)) for cost in costs[name]])
                for name in COST_SETS
            }
            for metric in COST_METRICS
        },
        "levels": dict(sorted(levels.items())),
        "compaction": {
            "accepted_compacted": len(compacted_costs),
            "summarization_requests": sum(cost.summaries for cost in compacted_costs),
            "agent_rows": kinds["agent"],
            "summary_rows": kinds["summary"],
        },
        "examples": _examples(campaign, accepted_ladders),
        "accepted": accepted,
        "solvable": solvable,
        "scale": scale_decision(head, accepted, solvable),
        "hinted": hinted_funnel(campaign, hinted_resolved, hinted_ladders, hinted_rows),
    }


def command_report(args: argparse.Namespace) -> None:
    report = build_report(args.campaign)
    _write_json(args.campaign / "metrics.json", report)
    (args.campaign / "report.md").write_text(render_markdown(report))
    print(json.dumps(report["funnel"]), flush=True)


def command_compare_teacher(args: argparse.Namespace) -> None:
    result = teacher_report(args.teacher, args.student)
    if result["tasks"] == 0:
        raise SystemExit(
            "no task is comparable: "
            f"teacher finished {result['teacher_done']}, student finished {result['student_done']}"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    _write_json(args.output / "metrics.json", result)
    text = render_teacher(result)
    (args.output / "report.md").write_text(text)
    print(text)


def command_inspect(args: argparse.Namespace) -> None:
    trajectory = load_trajectory(args.run, "inspect", "inspect")
    print(
        f"reasoning_key={trajectory.reasoning_key} compacted={trajectory.compacted} usages={len(trajectory.usages)}"
    )
    for index, step in enumerate(trajectory.steps):
        for call, result in zip(step.tool_calls, step.observations, strict=True):
            arguments = json.dumps(call.arguments)[:120]
            print(
                f"{index:02d} {call.name} {arguments} -> {result[:120]!r} (thought {len(step.reasoning)} chars)"
            )
    print(f"final: {trajectory.final_text[:200]!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compact Gemma trajectories under the L4 budget")
    commands = parser.add_subparsers(dest="command", required=True)

    def stage(name: str, handler: Any, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument(
            "--campaign", type=Path, required=name != "inspect", help="Campaign directory"
        )
        sub.set_defaults(handler=handler)
        return sub

    select = stage("select", command_select, "Filter and sample SWE-rebench-V2 tasks")
    select.add_argument("--rows", type=Path, required=True, help="Parquet file or JSONL rows")
    select.add_argument("--revision", required=True, help="Dataset revision of the rows")
    select.add_argument(
        "--cv2-manifest", type=Path, default=DEFAULT_MANIFEST, help="cv_v2 manifest"
    )
    select.add_argument("--size", type=int, default=300, help="Number of tasks to sample")
    select.add_argument("--per-repo", type=int, default=3, help="Maximum tasks per repository")
    select.add_argument("--salt", default=SAMPLE_SALT, help="Sampling salt")
    select.add_argument(
        "--exclude-campaign",
        type=Path,
        action="append",
        default=[],
        help="Exclude every repository of this campaign's tasks",
    )
    select.add_argument("--instance-id", action="append", default=[], help="Restrict to these IDs")
    stage("pull", command_pull, "Pull task images and record digests")
    serve = stage("serve", command_serve, "Serve Gemma replicas until interrupted")
    serve.add_argument("--gpus", default="6,7", help="Comma-separated physical GPU indices")
    serve.add_argument("--base-port", type=int, default=8600, help="Port of the first replica")
    serve.add_argument(
        "--cuda-compat",
        default=DEFAULT_CUDA_COMPAT,
        help="CUDA forward-compat library directory; empty string disables",
    )
    serve.add_argument(
        "--adapters-from",
        type=Path,
        default=None,
        help="Submission package whose adapters vLLM serves",
    )
    for name, handler in (
        ("gate", command_gate),
        ("rollout", command_rollout),
        ("ladder", command_ladder),
        ("export", command_export),
    ):
        sub = stage(name, handler, f"Run the {name} stage")
        sub.add_argument(
            "--submission", type=Path, default=DEFAULT_SUBMISSION, help="Agent package"
        )
        sub.add_argument("--ports", default="8600,8601", help="Comma-separated replica ports")
        sub.add_argument("--workers", type=int, default=8, help="Parallel jobs")
        sub.add_argument(
            "--retry-errors", action="store_true", help="Rerun jobs that ended with *_error"
        )
        if name == "rollout":
            sub.add_argument(
                "--unbounded-samples", type=int, default=4, help="Unbounded runs per task"
            )
            sub.add_argument(
                "--no-bounded", action="store_true", help="Skip the bounded run of each task"
            )
            sub.add_argument(
                "--hinted",
                action="store_true",
                help="Run only the hinted samples h1a..h3b of tasks with hints in hints.jsonl, "
                "skipping levels without a hint; --unbounded-samples and --no-bounded do not apply",
            )
        if name == "ladder":
            sub.add_argument(
                "--redo",
                action="store_true",
                help="Recompute every selected ladder job; earlier results are archived",
            )
            sub.add_argument(
                "--instance-id", action="append", default=[], help="Restrict to these task IDs"
            )
            sub.add_argument(
                "--hinted",
                action="store_true",
                help="Restrict to tasks that have hinted rollouts; use with --redo to recompute "
                "tasks that were no_success before the hinted rollouts",
            )
    hints = stage(
        "hints", command_hints, "Write hindsight hints for gate-passed tasks with no success"
    )
    hints.set_defaults(submission=DEFAULT_SUBMISSION)
    hints.add_argument("--ports", default="8600,8601", help="Comma-separated replica ports")
    hints.add_argument("--workers", type=int, default=8, help="Parallel jobs")
    hints.add_argument(
        "--retry-errors", action="store_true", help="Rerun jobs that ended with *_error"
    )
    stage("report", command_report, "Write metrics.json and report.md")
    compare = commands.add_parser(
        "compare-teacher", help="Compare a teacher campaign with the student's unbounded runs"
    )
    compare.add_argument("--teacher", type=Path, required=True, help="Teacher campaign directory")
    compare.add_argument("--student", type=Path, required=True, help="Student campaign directory")
    compare.add_argument(
        "--output", type=Path, required=True, help="Directory for metrics.json and report.md"
    )
    compare.set_defaults(handler=command_compare_teacher)
    inspect = stage("inspect", command_inspect, "Print a parsed trajectory")
    inspect.add_argument("--run", type=Path, required=True, help="Audit directory of one run")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "campaign", None) is not None:
        args.campaign = args.campaign.resolve()
    args.handler(args)
