import fcntl
import json
from pathlib import Path
from typing import Any

from gemma4_agent.evaluation import runner
from gemma4_agent.harnesses.candidates import registration
from scripts import ROOT
from scripts.runtime.diagnostics import create_diagnostic
from scripts.runtime.research_state import verify_snapshot


def evaluate(candidate: Path, *, port: int, audit_port: int) -> Path:
    """Probe effective loading before a complete, immutable development evaluation."""
    metadata = registration(candidate)
    label = metadata["method"]["method"] + "-adk"
    binding, gpu = runner.preflight()
    probe = create_diagnostic("research-compatibility")
    runner.populate(
        probe,
        ["httpx_3672"],
        binding,
        gpu,
        diagnostic=True,
        evidence=None,
        submission_source=candidate,
        candidate_label=label,
    )
    print(json.dumps({"candidate": label, "probe": str(probe)}), flush=True)
    runner.execute(probe, port=port, audit_port=audit_port)
    lock_path = ROOT / ".runtime/harness-registration.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = runner.register_baseline(probe, registration=metadata)
    print(json.dumps({"candidate": label, "experiment": str(run)}), flush=True)
    with (run / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runner.execute(run, port=port + 2, audit_port=audit_port + 2)
    report(run)
    return run


def report(run: Path) -> None:
    """Render completed measurements without interpreting them as paired gains."""
    plan = verify_snapshot(run)
    metrics = json.loads((run / "metrics.json").read_text())
    if metrics.get("incomplete") or metrics.get("status") != "done":
        raise ValueError("Complete experiment metrics are required")
    source = plan["method"]
    derived: dict[str, Any] = metrics["derived"]
    text = f"# {run.name} — {source['method']} ADK policy comparison\n\n"
    text += f"Mechanism: {source['mechanism']}.\n\n"
    source_pin = source.get("source_pin") or source["source_commit"]
    text += f"Source: [{source['source_url']}]({source['source_url']}), revision/content pin `{source_pin}`. "
    text += "Exact source files, license, adapted solver, wrapper and protocol are frozen in config/ and run.json.\n\n"
    text += f"Parent: {plan['parent_exp']}. Complete cv_v1 dev evaluation, all 75 tasks, "
    text += "one unseeded replicate. Identical parent sampling and operational budgets, no LoRA, "
    text += f"32768 context, H200 GPU {plan['hardware']['cuda_visible_devices']} TP=1. "
    text += "This is a bundled policy/workflow comparison, without paired RNG or component effect claims.\n\n"
    text += "## Results\n\n```json\n" + json.dumps(derived, indent=2) + "\n```\n\n"
    text += "## Compatibility limits\n\n"
    text += "\n".join("- " + value for value in source["compatibility_limitations"]) + "\n\n"
    text += "H200 measurements do not establish the 12-hour, 120-task, four-L4 competition budget. "
    text += "Selection/final task feedback was not used. Cross-repository transfer and L4 replay remain pending. "
    text += "Decision: inconclusive pending campaign comparison.\n\n"
    text += "Artifacts: run.json, metrics.json, per_task.jsonl, runtime_loading.json, config/, logs/, artifacts/.\n"
    (run / "experiment.md").write_text(text)
    with (ROOT / ".runtime/harness-registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = ROOT / "experiments/README.md"
        lines = index.read_text().splitlines()
        for position, line in enumerate(lines):
            if f"[{run.name}]" in line:
                lines[position] = (
                    f"| [{run.name}]({run.name}/experiment.md) | cv_v1 dev, unseeded replicate | "
                    f"75 complete | [Complete metrics]({run.name}/metrics.json) | inconclusive |"
                )
        index.write_text("\n".join(lines) + "\n")
