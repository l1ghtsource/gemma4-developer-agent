import asyncio
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma4_agent.evaluation.compatibility_fixture import create_fixture
from gemma4_agent.evaluation.external_split import freeze_external
from gemma4_agent.evaluation.failure_analysis import decode_observation
from gemma4_agent.evaluation.gemma4_parser import build_parser_overlay
from gemma4_agent.evaluation.kaggle_pool import jobs, prepare, start_servers, timestamp
from gemma4_agent.evaluation.trace_audit import actions_from_steps
from gemma4_agent.harnesses.kaggle_improvement import build_improvement
from scripts.runtime.research_state import tree_digest, write_json


def study_candidate(root: Path, item: dict[str, Any], output: Path) -> Path:
    """Advance the exact registered solver, rather than rebuilding mutable assets."""
    if "candidate_directory" in item:
        prepared = root / item["candidate_directory"]
        if not prepared.resolve().is_relative_to((root / ".runtime/diagnostics").resolve()):
            raise ValueError("Prepared candidates must be stored in technical diagnostics")
        metadata = json.loads((prepared / "candidate_source.json").read_text())
        digest = tree_digest(prepared / "submission")
        if digest != item["candidate_sha256"] or digest != metadata["candidate_sha256"]:
            raise ValueError("Prepared candidate digest mismatch")
        if metadata["method"] != item["method"] or metadata["variant"] != item["variant"]:
            raise ValueError("Prepared candidate method/variant mismatch")
        submission = output / "submission"
        shutil.copytree(prepared / "submission", submission)
        write_json(output / "candidate_source.json", metadata, exclusive=True)
        return submission
    if "candidate_run" not in item:
        return build_improvement(root, item["method"], item["variant"], output)
    parent = root / "experiments" / item["candidate_run"]
    if parent.resolve().parent != (root / "experiments").resolve():
        raise ValueError("Candidate reference must name a registered experiment")
    plan = json.loads((parent / "run.json").read_text())
    if json.loads((parent / "metrics.json").read_text())["status"] != "done":
        raise ValueError("A follow-up requires a complete candidate experiment")
    candidate = parent / "config/submission"
    digest = tree_digest(candidate)
    if digest != plan["candidate_sha256"] or digest != item["candidate_sha256"]:
        raise ValueError("Registered candidate digest mismatch")
    metadata = json.loads((parent / "config/candidate_source.json").read_text())
    if metadata["method"] != item["method"] or metadata["variant"] != item["variant"]:
        raise ValueError("Candidate method/variant mismatch")
    submission = output / "submission"
    shutil.copytree(candidate, submission)
    metadata.update(
        parent_exp=parent.name,
        single_change="Exact registered solver follow-up on a newly declared cohort; no package changes",
        candidate_sha256=digest,
        package_origin_exp=metadata.get("package_origin_exp", parent.name),
    )
    write_json(output / "candidate_source.json", metadata, exclusive=True)
    return submission


def wait_for_study(path: Path) -> None:
    """Sequence declared campaigns without competing for the same serving GPUs."""
    print(json.dumps({"waiting_for": str(path)}), flush=True)
    while True:
        state = json.loads(path.read_text())
        if state["status"] == "aborted":
            raise RuntimeError("Preceding study aborted; dependent campaign was not started")
        if state["status"] == "done":
            # The state is recorded before the controller's server cleanup.
            for _ in range(120):
                try:
                    os.kill(state["pid"], 0)
                except ProcessLookupError:
                    return
                time.sleep(1)
            raise TimeoutError("Preceding study controller is still cleaning up")
        time.sleep(30)


def validate_probe_context(probe: Path, fixture_id: str) -> None:
    """Check issue and stage-output delivery in actual HTTP requests, even after a PASS."""
    case = probe / "artifacts" / fixture_id
    tasks = probe / "config/evaluator-fixture/tasks.jsonl"
    task = next(
        json.loads(line)
        for line in tasks.read_text().splitlines()
        if json.loads(line)["instance_id"] == fixture_id
    )
    issue = " ".join(task["problem_statement"].split())
    first_requests: dict[str, dict[str, Any]] = {}
    for line in (case / "http_requests.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["request_kind"] != "agent":
            continue
        messages = row["request"]["messages"]
        system = "\n".join(str(m.get("content", "")) for m in messages if m["role"] == "system")
        name = re.search(r'Your internal name is "([^"]+)"', system)
        stage = name[1] if name else row["sampling_role"]
        first_requests.setdefault(stage, {"role": row["sampling_role"], "request": row["request"]})
    errors = []
    checks = {}
    metadata = json.loads((probe / "config/candidate_source.json").read_text())
    requirements = metadata.get("compatibility_requirements", {})
    if "thought_history_omitted" in requirements:
        from gemma4_agent.evaluation.thought_history_probe import validate_thought_history

        validate_thought_history(case, requirements["thought_history_omitted"]["thinking_budget"])
    if "contract_features" in requirements:
        from gemma4_agent.evaluation.contract_probe import validate_contract_features

        validate_contract_features(case, requirements["contract_features"])
    if requirements.get("staged_source_work"):
        from gemma4_agent.evaluation.expert_probe import validate_staged_source_work

        validate_staged_source_work(case, requirements["staged_source_work"], requirements["mode"])
    if metadata.get("compatibility_requirements", {}).get("independent_review"):
        from gemma4_agent.evaluation.review_probe import validate_review_probe

        validate_review_probe(case)
    expert_mode = metadata.get("compatibility_requirements", {}).get("adaptive_expert")
    if expert_mode:
        from gemma4_agent.evaluation.expert_probe import validate_expert_probe

        validate_expert_probe(case, expert_mode)
    single_payload = metadata.get("compatibility_requirements", {}).get("single_user_payload")
    payload_checks = {}
    for stage, row in first_requests.items():
        if row["role"] in {"finish", "bootstrap"}:
            continue
        text = " ".join(
            " ".join(str(m.get("content", "")) for m in row["request"]["messages"]).split()
        )
        checks[stage] = issue in text
        if not checks[stage]:
            errors.append("Issue missing from first model request of " + stage)
        if requirements.get("single_stage_issue"):
            counts = {
                role: " ".join(
                    " ".join(
                        str(m.get("content", ""))
                        for m in row["request"]["messages"]
                        if m["role"] == role
                    ).split()
                ).count(issue)
                for role in ("system", "user")
            }
            payload_checks[stage] = {"issue": counts}
            if sum(counts.values()) != 1:
                errors.append("Expected exactly one complete issue copy in stage: " + stage)
        if single_payload:
            messages = row["request"]["messages"]
            by_role = {
                role: " ".join(
                    " ".join(
                        str(m.get("content", "")) for m in messages if m["role"] == role
                    ).split()
                )
                for role in ("system", "user")
            }
            payload_checks[stage] = {}
            for label, payload in (
                ("issue", issue),
                ("hints", " ".join((task.get("hints_text") or "").split())),
            ):
                if not payload:
                    continue
                counts = {role: content.count(payload) for role, content in by_role.items()}
                payload_checks[stage][label] = counts
                if counts != {"system": 0, "user": 1}:
                    errors.append("Expected one complete SDK user copy of " + label + ": " + stage)
    if not checks:
        errors.append("No task-solving model request was recorded")
    workspace_request = any(
        tool.get("function", {}).get("name") in {"run_command", "run_skill_script"}
        for row in first_requests.values()
        for tool in row["request"].get("tools", [])
    )
    if not workspace_request:
        errors.append("No workspace-capable repair model request was recorded")
    trace = next((case / "evaluator/traces").glob("trace_*.json"))
    steps = json.loads(trace.read_text())["steps"]
    handoffs = {}
    for config in (probe / "config/submission").rglob("*.yaml"):
        text = config.read_text()
        key = re.search(r"(?m)^output_key:\s*(\w+)\s*$", text)
        name = re.search(r"(?m)^name:\s*([\w-]+)\s*$", text)
        if not key or not name:
            continue
        reports = [
            s.get("message", "")
            for s in steps
            if s.get("source") == "agent"
            and s.get("extra", {}).get("author") == name[1]
            and s.get("extra", {}).get("event_type") == "final"
            and s.get("message")
        ]
        report = " ".join(reports[-1].split()) if reports else ""
        delivered = bool(report) and any(
            report
            in " ".join(
                " ".join(
                    str(m.get("content", ""))
                    for m in row["request"]["messages"]
                    if m["role"] == "system"
                ).split()
            )
            for stage, row in first_requests.items()
            if stage != name[1]
        )
        handoffs[key[1]] = {"producer": name[1], "delivered": delivered}
        if not delivered:
            errors.append("Stage output was not delivered to another stage: " + key[1])
    write_json(
        case / "context_integrity.json",
        {
            "issue_sha256": hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
            "issue_present_by_stage": checks,
            "single_user_payload_by_stage": payload_checks,
            "workspace_request_present": workspace_request,
            "handoffs": handoffs,
            "errors": errors,
            "passed": not errors,
        },
    )
    if errors:
        raise ValueError("Compatibility context failed: " + "; ".join(errors))


def validate_probe(probe: Path, fixture_id: str) -> None:
    """Require real context delivery and declared submission behavior, not only a PASS."""
    case = probe / "artifacts" / fixture_id
    row = json.loads((case / "observation.json").read_text())
    if not row["resolved"] or not row["l4_clock_complete"] or row["http_sampling_errors"]:
        raise ValueError("Compatibility failed: " + probe.name)
    validate_probe_context(probe, fixture_id)
    metadata = json.loads((probe / "config/candidate_source.json").read_text())
    if metadata.get("compatibility_requirements", {}).get("stock_workspace_only"):
        from gemma4_agent.harnesses.candidates import BASIC_TOOLS

        requests = [
            json.loads(line) for line in (case / "http_requests.jsonl").read_text().splitlines()
        ]
        schemas = [
            {tool.get("function", {}).get("name") for tool in request["request"].get("tools", [])}
            for request in requests
            if request["request_kind"] == "agent" and request["request"].get("tools")
        ]
        if not schemas or any(schema != set(BASIC_TOOLS) for schema in schemas):
            raise ValueError("Stock workspace schemas differ: " + probe.name)
    if metadata.get("compatibility_requirements", {}).get("bootstrap_once"):
        trace = next((case / "evaluator/traces").glob("trace_*.json"))
        actions = actions_from_steps(json.loads(trace.read_text())["steps"])
        bootstraps = [
            a
            for a in actions
            if a["tool"] == "run_skill_script"
            and a["args"].get("skill_name") == "command-workbench"
            and a["args"].get("file_path") == "scripts/bootstrap.py"
        ]
        helper_calls = [
            a
            for a in actions
            if a["tool"] == "run_command"
            and "gemma-tools.py" in a["args"].get("command", "")
            and a["error_kind"] is None
        ]
        installed = (
            len(bootstraps) == 1
            and bootstraps[0]["error_kind"] is None
            and "Installed /tmp/gemma-tools.py" in bootstraps[0]["response"]
        )
        if not installed or not helper_calls:
            raise ValueError(
                "Guarded shell helper was not installed once and executed: " + probe.name
            )
        if metadata["compatibility_requirements"].get("guarded_edit") and not any(
            re.search(r"gemma-tools\.py\s+(replace|create)\b", a["args"].get("command", ""))
            and decode_observation(a["stdout"]).get("changed") is True
            for a in helper_calls
        ):
            raise ValueError("Guarded helper did not perform an actual source edit: " + probe.name)
    if "finish" in metadata.get("stage_sampling", {}):
        trace = next((case / "evaluator/traces").glob("trace_*.json"))
        actions = actions_from_steps(json.loads(trace.read_text())["steps"])
        finish = [a for a in actions if a["author"] == "patch_finisher"]
        if len(finish) != 1 or finish[0]["tool"] != "submit_patch":
            raise ValueError("Finisher did not submit exactly once: " + probe.name)
    if "bootstrap" in metadata.get("stage_sampling", {}):
        trace = next((case / "evaluator/traces").glob("trace_*.json"))
        actions = actions_from_steps(json.loads(trace.read_text())["steps"])
        bootstrap = [a for a in actions if a["author"] == "workspace_bootstrap"]
        if (
            not bootstrap
            or len(bootstrap) > 4
            or any(
                a["tool"] not in {"list_skills", "load_skill", "run_skill_script"}
                or (
                    a["tool"] == "run_skill_script"
                    and (
                        a["args"].get("file_path") != "scripts/bootstrap.py"
                        or a["args"].get("args")
                        or a["args"].get("positional_args")
                    )
                )
                for a in bootstrap
            )
        ):
            raise ValueError("Bootstrap continued task work instead of ending: " + probe.name)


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
    evaluation_sdk = None
    if spec.get("evaluation_sdk"):
        sdk_spec = spec["evaluation_sdk"]
        evaluation_sdk = root / sdk_spec["directory"]
        if not evaluation_sdk.resolve().is_relative_to((root / ".runtime/diagnostics").resolve()):
            raise ValueError("Evaluation SDK must be stored in technical diagnostics")
        if tree_digest(evaluation_sdk) != sdk_spec["sha256"]:
            raise ValueError("Evaluation SDK digest mismatch")
        for name, expected in sdk_spec["versions"].items():
            if importlib.metadata.version(name) != expected:
                raise ValueError("Controller must load the declared evaluation SDK: " + name)
    backend = root / ".runtime/diagnostics/cv2-migration/backend"
    candidates = []
    probes = []
    profile = spec.get("compatibility_fixture_profile", "value")
    if profile not in {"value", "public_default", "public_callers", "public_contracts"}:
        raise ValueError("Unknown technical fixture profile")
    fixture, fixture_id = create_fixture(
        diagnostic / "technical-fixture",
        public_default=profile == "public_default",
        public_callers=profile == "public_callers",
        public_contracts=profile == "public_contracts",
    )
    for item in spec["candidates"]:
        name = item["method"] + "-" + item["variant"]
        candidate = study_candidate(root, item, diagnostic / "candidates" / name)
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
            common_runtime_change=spec.get("common_runtime_change"),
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
            evaluation_sdk=evaluation_sdk,
        )
        probes.append(probe)
    adapters = spec.get("serving_adapters")
    if adapters:
        for name, path in adapters.items():
            adapter = Path(path)
            if tree_digest(adapter) != spec["serving_adapter_hashes"][name]:
                raise ValueError("Serving adapter differs from the frozen study specification")
    servers, startup_s = start_servers(root, diagnostic, base_port, parser_overlay, adapters)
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
            validate_probe(probe, fixture_id)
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
                    evaluation_sdk=evaluation_sdk,
                )
                shutil.copy2(
                    probe / "artifacts" / fixture_id / "observation.json",
                    run / "artifacts/compatibility.json",
                )
                runs.append(run)
                index = root / "experiments/README.md"
                divider = "|---|---|---:|---|---|\n"
                text = index.read_text()
                budgets = json.loads((candidate.parent / "candidate_source.json").read_text())[
                    "evaluation_budgets"
                ]
                seconds = budgets["max_time_minutes"] * 60
                row = f"| [{run.name}]({run.name}/experiment.md) | cv_v2 {spec['purpose']}, {seconds:g}s | {len(ids)} planned | — | planned |\n"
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
