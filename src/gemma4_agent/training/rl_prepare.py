import hashlib
import json
import shlex
import shutil
from pathlib import Path
from typing import Any

from gemma4_agent.training.rl_objective import RLObjective
from gemma4_agent.training.storage import check_working_storage


def prepare_native_runtime(
    source: Path,
    native_plan: Path,
    checkpoint: Path,
    base: Path,
    output: Path,
    project_root: Path,
    workspace: Path,
    iterations: int,
    tasks_per_update: int = 8,
) -> dict[str, Any]:
    """Make an independent runtime/config; preparation never starts inference or training."""
    if iterations < 1 or not 1 <= tasks_per_update <= 16:
        raise ValueError("Declare iterations and at most16tasks per fresh update")
    if not output.resolve().is_relative_to(workspace.resolve()) or output.exists():
        raise ValueError("Use a new output under the allocated workspace")
    check_working_storage(workspace, {"parent": output.parent}, 80 * 2**30)
    plan = json.loads(native_plan.read_text())
    groups = plan["stages"]["andrey1752"]
    tasks = []
    for group in groups:
        path = source / group["tasks"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != group["sha256"]:
            raise ValueError("Inherited original task bytes changed")
        tasks.extend(json.loads(line)["instance_id"] for line in path.read_text().splitlines())
    if len(tasks) != 1752 or len(set(tasks)) != 1752:
        raise ValueError("Retain the original1752-task train manifest")
    batches = [tasks[i : i + tasks_per_update] for i in range(0, len(tasks), tasks_per_update)]
    if iterations > len(batches):
        raise ValueError("Register an explicit new epoch instead of silently recycling tasks")
    output.mkdir()
    runtime = output / "native"
    runtime.mkdir()
    pins = {}
    for directory in ("scripts", "sft", "serve"):
        for path in (source / directory).rglob("*"):
            relative = path.relative_to(source)
            if not path.is_file() or path.suffix not in (".py", ".sh"):
                continue
            if {"runs", "data", "reports", "__pycache__"} & set(relative.parts):
                continue
            target = runtime / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            pins[str(relative)] = hashlib.sha256(target.read_bytes()).hexdigest()
    for name in (
        ".venv-v29",
        "serve-gemma",
        "train",
        "data_local",
        "models",
        "nd2",
        "ext_l9",
        "smith_l9",
        "rebench_l9",
        "ext",
    ):
        (runtime / name).symlink_to((source / name).resolve(), target_is_directory=True)
    (runtime / "splits").mkdir()
    for group in [*groups, plan["validation"]]:
        target = runtime / group["tasks"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / group["tasks"], target)
    (runtime / "agents").mkdir()
    (runtime / "logs").mkdir()
    (runtime / "results").mkdir()
    # Short IPC paths matter independently from available data-volume capacity.
    suffix = hashlib.sha256(str(output).encode()).hexdigest()[:8]
    native, ipc = workspace / f"n{suffix}", workspace / f"i{suffix}"
    native.mkdir(exist_ok=False)
    ipc.mkdir(exist_ok=False)
    (runtime / "tmp").symlink_to(native, target_is_directory=True)
    env = {k: str(native) for k in ("TMPDIR", "TMP", "TEMP", "SWE_SANDBOX_TMP")}
    for key in (
        "UV_CACHE_DIR",
        "HF_HOME",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "PIP_CACHE_DIR",
        "VLLM_CACHE_ROOT",
    ):
        path = output / "cache" / key.lower()
        path.mkdir(parents=True)
        env[key] = str(path)
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        UV_PYTHON="/home/a_akifev/.pyenv/versions/3.12.11/bin/python3.12",
        ISOLATE_HIDE="/data /home /tmp /run",
        NO_PROXY="localhost,127.0.0.1,::1",
        no_proxy="localhost,127.0.0.1,::1",
    )
    (runtime / "env.sh").write_text(
        "\n".join(f"export {k}={shlex.quote(v)}" for k, v in env.items()) + "\n"
    )
    environment = output / "environment.json"
    environment.write_text(json.dumps(env, indent=2))
    frozen_plan = output / "native-plan.json"
    shutil.copy2(native_plan, frozen_plan)
    manifest = output / "native-source.json"
    manifest.write_text(json.dumps(pins, indent=2))
    from dataclasses import asdict

    config = {
        "schema": "exact_native_rl_v1",
        "workspace": str(workspace.resolve()),
        "project_root": str(project_root.resolve()),
        "native_runtime": str(runtime.resolve()),
        "native_source": str(manifest.resolve()),
        "native_source_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "native_plan": str(frozen_plan.resolve()),
        "native_plan_sha256": hashlib.sha256(frozen_plan.read_bytes()).hexdigest(),
        "environment": str(environment.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "base": str(base.resolve()),
        "actor_template": str((source / "agents/validate").resolve()),
        "gpus": [4, 5, 6, 7],
        "server_ports": [9740, 9741, 9742, 9743],
        "proxy_ports": [9750, 9751, 9752, 9753],
        "ipc": str(ipc.resolve()),
        "group_size": 4,
        "max_total_node_evals": 24,
        "max_tasks_per_update": tasks_per_update,
        "task_batches": batches[:iterations],
        "output": str((output / "online").resolve()),
        "objective": asdict(RLObjective()),
        "learning_rate": 5e-5,
        "optimizer_retention": "latest",
        "compress_captures": True,
        "sandbox_pythons": {
            k: f"/home/a_akifev/.pyenv/versions/{v}/bin/python{k}"
            for k, v in {
                "3.10": "3.10.18",
                "3.11": "3.11.13",
                "3.12": "3.12.11",
                "3.13": "3.13.7",
            }.items()
        },
        "logprobs_mode": "processed_logprobs",
        "top_p": 1.0,
        "research_registered": False,
        "model_or_task_calls_at_preparation": 0,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2))
    return config
