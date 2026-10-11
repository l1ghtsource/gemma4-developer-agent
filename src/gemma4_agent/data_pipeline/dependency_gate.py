import json
from pathlib import Path

from gemma4_agent.data_pipeline.models import sha256


def per_task_dependencies(output: Path) -> bool:
    path = output / "dependency-repair-gate.json"
    return path.exists() and json.loads(path.read_text()).get("mode") == "per_task"


def held_runtime_tasks(output: Path) -> set[str]:
    path = output / "dependency-repair-gate.json"
    if not path.exists():
        return set()
    gate = json.loads(path.read_text())
    holds = [*gate.get("runtime_blockers", []), *gate.get("task_holds", [])]
    if any(not isinstance(hold.get("task_id"), str) for hold in holds):
        raise ValueError("Runtime holds require explicit task IDs")
    return {hold["task_id"] for hold in holds}


def environment_inputs_hash(output: Path, task_id: str, code_hash: str) -> str:
    paths = [
        output / "extra-dependencies" / (task_id + ".json"),
        output / "runtime-profiles" / (task_id + ".json"),
        output / "native-python-images.json",
    ]
    runtime = paths[1]
    if runtime.exists():
        try:
            profile = json.loads(runtime.read_text())
            if profile.get("conda_repository"):
                paths.append(Path(profile["conda_repository"]) / "complete.json")
        except (ValueError, TypeError, AttributeError):
            pass
    return sha256(
        json.dumps(
            [
                code_hash,
                [
                    (str(path), sha256(path.read_bytes()) if path.exists() else None)
                    for path in paths
                ],
            ]
        )
    )
