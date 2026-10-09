import asyncio
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.evaluation.compatibility_fixture import create_fixture
from gemma4_agent.evaluation.external_split import freeze_external
from gemma4_agent.evaluation.gemma4_parser import build_parser_overlay
from gemma4_agent.evaluation.kaggle_pool import jobs, prepare, start_servers, timestamp
from gemma4_agent.harnesses.kaggle_improvement import build_improvement
from scripts.runtime.research_state import write_json


def launch_study(root: Path, specification: Path, *, base_port: int = 8440) -> None:
    """Register matched development cohorts separately from complete external317 evaluations."""
    freeze_external(root, root / "data/external317", check=True)
    spec = json.loads(specification.read_text())
    frozen_ids = (root / "experiments/_splits/cv_v2/external_dev_ids.txt").read_text().splitlines()
    ids = spec["task_ids"]
    if len(set(ids)) != len(ids) or not set(ids) <= set(frozen_ids):
        raise ValueError("Study IDs must be unique permitted external development tasks")
    if spec["purpose"] == "full_comparison" and ids != frozen_ids:
        raise ValueError("Full comparison must preserve exact external317 order")
    diagnostic = (
        root
        / ".runtime/diagnostics/development-study"
        / datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    )
    diagnostic.mkdir(parents=True, exist_ok=False)
    shutil.copy2(specification, diagnostic / "study.json")
    write_json(
        diagnostic / "source_revision.json",
        {
            "specification_sha256": hashlib.sha256(specification.read_bytes()).hexdigest(),
            "git_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
        },
    )
    parser_overlay, _ = build_parser_overlay(root, diagnostic / "parser-overlay")
    backend = root / ".runtime/diagnostics/cv2-migration/backend"
    candidates = []
    probes = []
    fixture, fixture_id = create_fixture(diagnostic / "technical-fixture")
    for item in spec["candidates"]:
        name = item["method"] + "-" + item["variant"]
        candidate = build_improvement(
            root, item["method"], item["variant"], diagnostic / "candidates" / name
        )
        metadata = json.loads((candidate.parent / "candidate_source.json").read_text())
        metadata.update(
            run_type="evaluation" if spec["purpose"] == "full_comparison" else "prompt_search",
            development_cohort={
                "purpose": spec["purpose"],
                "selection": spec["cohort_selection"],
                "n": len(ids),
                "specification_sha256": hashlib.sha256(specification.read_bytes()).hexdigest(),
            },
            search_budget={
                "candidates": len(spec["candidates"]),
                "observations_per_candidate": len(ids),
                "replicates": 1,
            },
            selection_rule=spec["selection_rule"],
        )
        write_json(candidate.parent / "candidate_source.json", metadata)
        candidates.append(candidate)
        probe = diagnostic / "probes" / name
        prepare(
            root,
            probe,
            candidate,
            [fixture_id],
            backend,
            diagnostic=True,
            fixture=fixture,
            parser_overlay=parser_overlay,
        )
        probes.append(probe)
    servers, startup_s = start_servers(root, diagnostic, base_port, parser_overlay)
    ports = list(range(base_port, base_port + 4))
    state: dict[str, Any] = {
        "pid": os.getpid(),
        "status": "compatibility",
        "workers_per_gpu": 12,
        "startup_s": startup_s,
        "servers": [
            {"gpu": g, "port": p, "pid": s.process.pid}
            for g, p, s in zip([4, 5, 6, 7], ports, servers, strict=True)
        ],
        "experiments": [],
    }
    write_json(diagnostic / "pool.json", state)
    runs = []
    try:
        asyncio.run(
            jobs(root, probes, [fixture_id], ports, 12, startup_s=startup_s, diagnostic=True)
        )
        for probe in probes:
            row = json.loads((probe / "artifacts" / fixture_id / "observation.json").read_text())
            if not row["resolved"] or not row["l4_clock_complete"] or row["http_sampling_errors"]:
                raise ValueError("Compatibility failed: " + probe.name)
        with (root / ".runtime/harness-registration.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            number = max(
                int(p.name.split("_")[1])
                for p in (root / "experiments").iterdir()
                if p.is_dir() and p.name != "_splits"
            )
            for candidate, probe in zip(candidates, probes, strict=True):
                number += 1
                run = (
                    root
                    / "experiments"
                    / f"{datetime.now(UTC):%Y-%m-%d}_{number:03d}_{candidate.parent.name}-{'cv2' if spec['purpose'] == 'full_comparison' else 'regression'}"
                )
                prepare(
                    root,
                    run,
                    candidate,
                    ids,
                    backend,
                    diagnostic=False,
                    parser_overlay=parser_overlay,
                )
                shutil.copy2(
                    probe / "artifacts" / fixture_id / "observation.json",
                    run / "artifacts/compatibility.json",
                )
                runs.append(run)
                index = root / "experiments/README.md"
                divider = "|---|---|---:|---|---|\n"
                text = index.read_text()
                row = f"| [{run.name}]({run.name}/experiment.md) | cv_v2 {spec['purpose']}, 240s | {len(ids)} planned | — | planned |\n"
                if text.count(divider) != 1:
                    raise ValueError("Ambiguous research index")
                index.write_text(text.replace(divider, divider + row))
        state.update(
            status="research",
            research_started_at_utc=timestamp(),
            experiments=[str(run) for run in runs],
            planned_observations=len(runs) * len(ids),
        )
        write_json(diagnostic / "pool.json", state)
        for run in runs:
            metric = json.loads((run / "metrics.json").read_text())
            write_json(
                run / "metrics.json", metric | {"status": "running", "started_at_utc": timestamp()}
            )
        asyncio.run(jobs(root, runs, ids, ports, 12, startup_s=startup_s, diagnostic=False))
        state.update(status="done", finished_at_utc=timestamp())
        write_json(diagnostic / "pool.json", state)
    except BaseException as error:
        state.update(
            status="aborted", finished_at_utc=timestamp(), error=f"{type(error).__name__}: {error}"
        )
        write_json(diagnostic / "pool.json", state)
        for run in runs:
            metric = json.loads((run / "metrics.json").read_text())
            if metric["status"] != "done":
                write_json(
                    run / "metrics.json",
                    metric | {"status": "aborted", "incomplete": True, "decision": "inconclusive"},
                )
        raise
    finally:
        for server in servers:
            server.stop()
