import ast
import json
from pathlib import Path

from gemma4_agent.data_pipeline.models import sha256


def environment_implementation_hash(directory: Path | None = None) -> str:
    directory = directory or Path(__file__).parent
    names = [
        "environment.py",
        "tox_dependencies.py",
        "setup_metadata.py",
        "snapshot_metadata.py",
        "native_environment.py",
        "wheelhouse.py",
        "source_wheelhouse.py",
        "package_builder.py",
        "package_cache.py",
        "package_index.py",
        "dependency_budget.py",
        "verification.py",
        "stage.py",
        "models.py",
        "conda_runtime.py",
        "runtime_repairs.py",
    ]
    module = ast.parse((directory / "mass_verification.py").read_text())
    packages = next(
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "MODULE_PACKAGES"
            for target in node.targets
        )
    )
    inference = [
        ast.dump(node, include_attributes=False)
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"missing_packages", "observed_module_packages"}
    ]
    recipes = []
    for function in module.body:
        if not isinstance(function, ast.FunctionDef) or function.name != "process_job":
            continue
        recording = False
        for node in function.body:
            targets = node.targets if isinstance(node, ast.Assign) else []
            if any(isinstance(target, ast.Name) and target.id == "record" for target in targets):
                break
            if any(isinstance(target, ast.Name) and target.id == "profile" for target in targets):
                recording = True
            if recording:
                recipes.append(ast.dump(node, include_attributes=False))
    return sha256(
        json.dumps(
            [
                [
                    (
                        name,
                        sha256((directory / name).read_bytes())
                        if (directory / name).exists()
                        else None,
                    )
                    for name in names
                ],
                packages,
                inference,
                recipes,
            ],
            sort_keys=True,
        )
    )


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
