import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from gemma4_agent.evaluation.development_study import launch_study
from gemma4_agent.training.campaign import serving_gate, wait_for_gpus
from gemma4_agent.trajectories.contracts import digest, write_json
from scripts.runtime.research_state import tree_digest


def fixed_benchmark_ids(ids: list[str], count: int, seed: str) -> list[str]:
    if len(set(ids)) != len(ids) or not 1 <= count <= len(ids):
        raise ValueError("Invalid fixed benchmark universe or size")
    selected = set(
        sorted(ids, key=lambda iid: hashlib.sha256((seed + "\n" + iid).encode()).digest())[:count]
    )
    return [iid for iid in ids if iid in selected]


def candidate(
    root: Path, parent: Path, output: Path, variant: str, adapter: Path | None
) -> dict[str, Any]:
    shutil.copytree(parent / "config/submission", output / "submission")
    metadata = json.loads((parent / "config/candidate_source.json").read_text())
    if adapter is not None:
        target = output / "submission/adapters/action_sft_v1"
        shutil.copytree(adapter, target)
        agent = output / "submission/agent.yaml"
        text = agent.read_text()
        if "\nadapter:" in text:
            raise ValueError("The control already declares an adapter")
        agent.write_text(
            text.replace("\ninstruction:", "\nadapter: action_sft_v1\ninstruction:", 1)
        )
    metadata.update(
        variant=variant,
        parent_exp=parent.name,
        candidate_sha256=tree_digest(output / "submission"),
        hypothesis="Compare one epoch old action-SFT with contemporaneous exact no-LoRA w4 control",
        single_change="Sole trained root LoRA adapter"
        if adapter
        else "Contemporaneous unchanged no-LoRA control",
    )
    write_json(output / "candidate_source.json", metadata)
    return {
        "candidate_directory": str(output.relative_to(root)),
        "candidate_sha256": metadata["candidate_sha256"],
        "method": metadata["method"],
        "variant": variant,
    }


def _run_benchmark(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text())
    root, output = Path(plan["root"]), Path(plan["directory"])
    for path, expected in plan["source_hashes"].items():
        if digest(Path(plan["source"]) / path) != expected:
            raise ValueError("Frozen benchmark source changed: " + path)
    status = output / "status.json"
    while True:
        path = Path(plan["training_state"])
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get("stage") == "failed":
            write_json(status, {"stage": "blocked_by_training_failure", "training_state": state})
            return
        if state.get("stage") == "trained_evaluation_pending":
            break
        write_json(
            status,
            {
                "stage": "waiting_for_training",
                "training_stage": state.get("stage"),
                "at": time.time(),
            },
        )
        time.sleep(30)
    adapter = Path(plan["training_experiment"]) / "artifacts/training/action-sft-v1"
    wait_for_gpus([4, 5, 6, 7], status)
    gate = output / "final-adapter-gate"
    gate.mkdir()
    serving_gate(root, Path(plan["source"]), gate, adapter, Path(plan["parser_overlay"]), 4)
    wait_for_gpus([4, 5, 6, 7], status)
    parent = root / "experiments/2026-10-10_331_baseline-control360-cv2"
    if tree_digest(parent / "config/submission") != plan["harness_sha256"]:
        raise ValueError("Frozen control package changed")
    items = [
        candidate(root, parent, output / "control", "control360-sft60", None),
        candidate(root, parent, output / "trained", "action-sft360-sft60", adapter),
    ]
    sdk = Path(plan["evaluation_sdk"])
    spec = {
        "purpose": "sft_quick_comparison",
        "task_ids": plan["task_ids"],
        "candidates": items,
        "cohort_selection": {
            "description": "User-authorized fixed60 label-free SHA256 subset of external317, retained in source order. Same60 tasks in both arms; development comparison, not full317 or blind.",
            "seed": plan["seed"],
            "ids_sha256": plan["ids_sha256"],
        },
        "selection_rule": "Finish both60 observations, retain all errors/timeouts and compare matched gains/losses plus complete nested usage and runtime. One preregistered checkpoint, no oracle union or reselection.",
        "evaluation_sdk": {
            "directory": str(sdk.relative_to(root)),
            "sha256": tree_digest(sdk),
            "versions": {
                "swegemma": "0.2.11",
                "adk-submission": "0.2.13",
                "adk-eval-core": "0.1.0",
            },
        },
        "serving_adapters": {"action_sft_v1": str(adapter)},
        "serving_adapter_hashes": {"action_sft_v1": tree_digest(adapter)},
        "common_runtime_change": "Adapter-aware shared servers and explicit official adapter manifests in both workers. Solver/tools/prompts/sampling/budget/scorer unchanged; only trained root declares LoRA.",
    }
    write_json(output / "study.json", spec)
    write_json(
        status,
        {
            "stage": "matched60_compatibility_and_benchmark",
            "adapter_sha256": digest(adapter / "adapter_model.safetensors"),
        },
    )
    launch_study(root, output / "study.json", base_port=9620)
    write_json(status, {"stage": "benchmark_complete", "planned_observations": 120, "cohort_n": 60})


def run_benchmark(plan_path: Path) -> None:
    """Record controller failure without leaving a dead process marked as running."""
    plan = json.loads(plan_path.read_text())
    status = Path(plan["directory"]) / "status.json"
    try:
        _run_benchmark(plan_path)
    except Exception as exc:
        prior = json.loads(status.read_text()) if status.exists() else None
        write_json(
            status,
            {
                "stage": "failed",
                "previous_state": prior,
                "error": f"{type(exc).__name__}: {exc}",
                "at": time.time(),
            },
        )
        raise
