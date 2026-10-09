import fcntl
import hashlib
import importlib.metadata
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.evaluation.external_split import freeze_external
from gemma4_agent.evaluation.kaggle_pool import jobs, rebuild, start_servers, timestamp
from scripts.runtime.research_state import tree_digest, tree_hashes, write_json
from scripts.runtime.runtime_tools import MODEL


def verify_run(run: Path, ids: list[str]) -> dict[str, Any]:
    """Reject changed execution inputs before retaining or retrying observations."""
    plan = json.loads((run / "run.json").read_text())
    actual = {"config/" + p: h for p, h in tree_hashes(run / "config").items()} | {
        "splits/" + p: h for p, h in tree_hashes(run / "splits").items()
    }
    if (
        actual != plan["input_hashes"]
        or tree_digest(run / "config/submission") != plan["candidate_sha256"]
    ):
        raise ValueError("Frozen execution inputs changed: " + run.name)
    if (run / "splits/eval_ids.txt").read_text().splitlines() != ids:
        raise ValueError("Continuation task order differs: " + run.name)
    if plan["schema_version"] != "experiment_v2" or plan["split_id"] != "cv_v2":
        raise ValueError("Continuation requires registered cv_v2 research inputs")
    for name, version in plan["harness"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Runtime package changed: " + name)
    uv = plan["sandbox_uv"]
    if hashlib.sha256(Path(uv["path"]).read_bytes()).hexdigest() != uv["sha256"]:
        raise ValueError("Sandbox uv changed")
    return plan


def prepare_continuation(
    root: Path, previous: Path, diagnostic: Path
) -> tuple[list[Path], list[str]]:
    """Keep all completed outcomes and preserve incomplete attempts before operational recovery."""
    pool = json.loads((previous / "pool.json").read_text())
    try:
        os.kill(pool["pid"], 0)
    except ProcessLookupError:
        pass
    else:
        raise ValueError("Previous campaign process is still alive")
    runs = [Path(p) for p in pool["experiments"]]
    ids = (root / "experiments/_splits/cv_v2/external_dev_ids.txt").read_text().splitlines()
    journal: dict[str, Any] = {"at_utc": timestamp(), "previous": str(previous), "runs": {}}
    states = {}
    for run in runs:
        if not run.resolve().is_relative_to((root / "experiments").resolve()):
            raise ValueError("Run outside this repository")
        verify_run(run, ids)
        state = json.loads((run / "metrics.json").read_text())
        if state["status"] not in {"aborted", "done"}:
            raise ValueError("Continuation requires an aborted campaign")
        states[run.name] = state
        preserved = {}
        interrupted = []
        interrupted_hashes = {}
        for iid in ids:
            directory = run / "artifacts" / iid
            observation = directory / "observation.json"
            if observation.is_file():
                row = json.loads(observation.read_text())
                if row["instance_id"] != iid or row["seed"] is not None or row["replicate_id"] != 0:
                    raise ValueError("Unexpected observation identity")
                preserved[iid] = hashlib.sha256(observation.read_bytes()).hexdigest()
            elif directory.exists() or (run / "logs" / (iid + ".log")).exists():
                interrupted.append(iid)
                log = run / "logs" / (iid + ".log")
                interrupted_hashes[iid] = {
                    "artifacts": tree_hashes(directory) if directory.exists() else {},
                    "log": hashlib.sha256(log.read_bytes()).hexdigest() if log.exists() else None,
                }
        journal["runs"][run.name] = {
            "run_json_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
            "preserved_observation_sha256": preserved,
            "interrupted_task_ids": interrupted,
            "interrupted_evidence_sha256": interrupted_hashes,
        }
    write_json(diagnostic / "previous_pool.json", pool, exclusive=True)
    write_json(diagnostic / "previous_metrics.json", states, exclusive=True)
    write_json(diagnostic / "continuation.json", journal, exclusive=True)
    for run in runs:
        for iid in journal["runs"][run.name]["interrupted_task_ids"]:
            old = run / "artifacts" / iid
            retained = run / "artifacts/.interrupted" / diagnostic.name / iid
            retained.parent.mkdir(parents=True, exist_ok=True)
            if old.exists():
                old.rename(retained)
            else:
                retained.mkdir()
            log = run / "logs" / (iid + ".log")
            if log.exists():
                log.rename(retained / "worker-process.log")
    return runs, ids


def resume_campaign(root: Path, previous: Path) -> None:
    """Continue frozen runs with a corrected host controller, without re-evaluating completed tasks."""
    import asyncio

    with (root / ".runtime/kaggle-continuation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_external(root, root / "data/external317", check=True)
        diagnostic = (
            root
            / ".runtime/diagnostics/kaggle-pool"
            / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-resume")
        )
        diagnostic.mkdir(parents=True, exist_ok=False)
        runs, ids = prepare_continuation(root, previous, diagnostic)
        old = json.loads((previous / "pool.json").read_text())
        for run in runs:
            plan = json.loads((run / "run.json").read_text())
            if (
                hashlib.sha256((MODEL / "download_manifest.json").read_bytes()).hexdigest()
                != plan["model_manifest_sha256"]
            ):
                raise ValueError("Model manifest changed")
        ports = [s["port"] for s in old["servers"]]
        if ports != list(range(ports[0], ports[0] + 4)):
            raise ValueError("Unexpected server ports")
        parser_overlay = continuation_parser(runs)
        servers, startup_s = start_servers(root, diagnostic, ports[0], parser_overlay)
        startup_total = old.get("startup_s_total", old["startup_s"]) + startup_s
        journal = json.loads((diagnostic / "continuation.json").read_text())
        pool = old | {
            "pid": os.getpid(),
            "servers": [
                {"gpu": g, "port": p, "pid": s.process.pid}
                for g, p, s in zip([4, 5, 6, 7], ports, servers, strict=True)
            ],
            "status": "research",
            "research_started_at_utc": timestamp(),
            "previous_campaign": str(previous),
            "startup_s": startup_s,
            "startup_s_total": startup_total,
            "controller_sha256": tree_digest(root / "src/gemma4_agent/evaluation"),
        }
        write_json(diagnostic / "pool.json", pool, exclusive=True)
        write_json(
            previous / "pool.json", old | {"status": "aborted", "continued_in": str(diagnostic)}
        )
        try:
            for run in runs:
                state = json.loads((run / "metrics.json").read_text())
                event = journal["runs"][run.name] | {
                    "diagnostic": str(diagnostic),
                    "at_utc": timestamp(),
                    "reason": state.pop("error", None),
                }
                state.setdefault("continuations", []).append(event)
                if state["status"] != "done":
                    state.update(status="running", decision="pending")
                write_json(run / "metrics.json", state)
                rebuild(run, ids, startup_s=startup_total, diagnostic=False)
            asyncio.run(
                jobs(
                    root,
                    runs,
                    ids,
                    ports,
                    old["workers_per_gpu"],
                    startup_s=startup_total,
                    diagnostic=False,
                )
            )
            write_json(
                diagnostic / "pool.json", pool | {"status": "done", "finished_at_utc": timestamp()}
            )
        except BaseException as error:
            failure = {"error": f"{type(error).__name__}: {error}", "at_utc": timestamp()}
            write_json(diagnostic / "failure.json", failure)
            write_json(diagnostic / "pool.json", pool | {"status": "aborted"} | failure)
            for run in runs:
                state = json.loads((run / "metrics.json").read_text())
                if state["status"] != "done":
                    write_json(
                        run / "metrics.json",
                        state
                        | {"status": "aborted", "decision": "inconclusive", "error": str(error)},
                    )
            raise
        finally:
            for server in servers:
                server.stop()


def continuation_parser(runs: list[Path]) -> Path | None:
    """Continue with the same frozen serving patch, or stock parser for old runs."""
    records = [
        json.loads((run / "run.json").read_text()).get("serving_parser_overlay") for run in runs
    ]
    if not records or any(record != records[0] for record in records):
        raise ValueError("Continuation serving parser differs between runs")
    if records[0] is None:
        return None
    directory = runs[0] / "config/serving-overlay"
    if json.loads((directory / "metadata.json").read_text()) != records[0]:
        raise ValueError("Frozen serving parser metadata changed")
    for filename, key in (
        ("gemma4_tool_parser.py", "patched_sha256"),
        ("sitecustomize.py", "bootstrap_sha256"),
    ):
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != records[0][key]:
            raise ValueError("Frozen serving parser input changed")
    return directory
