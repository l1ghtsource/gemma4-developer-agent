import hashlib
import json
import os
import subprocess
from pathlib import Path


BASE = Path("/data/projects/ryzhichkin/gemma4-developer-agent")
EXP = BASE / "experiments/2026-10-12_355_indexed-review-compression20"
REG = Path(__file__).parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


registration = json.loads((REG / "registration.json").read_text())
if (REG / "result.json").exists() or (EXP / "analysis.json").exists():
    raise ValueError("Analysis already executed; preserve its output")
if sha(EXP / "run.json") != registration["run_sha256"]:
    raise ValueError("Run registration changed")
for name, expected in registration["source_hashes"].items():
    if sha(REG / name) != expected:
        raise ValueError("Registered analysis source changed")
state = json.loads((BASE / ".runtime/diagnostics/teacher-factory/20261012/indexed-compression20/state.json").read_text())
if state["status"] != "done":
    raise ValueError("Research campaign has not completed")
run = json.loads((EXP / "run.json").read_text())
ids = json.loads((EXP / "splits/task_ids.json").read_text())
inputs = {}
for name, arm in run["arms"].items():
    root = Path(arm["root"])
    paths = [root / "artifacts" / iid / "result.json" for iid in ids] + [root / "sft-audit.json", root / "sft-audited.jsonl"]
    inputs[name] = {str(path): sha(path) for path in paths}
(REG / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
source = REG / "source"
env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(source / "src") + ":" + str(source)}
with (REG / "analysis.log").open("w") as log:
    result = subprocess.run([registration["runtime_python"], "-m", "scripts.trajectories.compare", "--experiment", str(EXP), "--output", str(EXP / "analysis.json")], cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
summary = {"returncode": result.returncode, "run_sha256": registration["run_sha256"], "inputs_sha256": sha(REG / "inputs.json"), "analysis_sha256": sha(EXP / "analysis.json") if (EXP / "analysis.json").exists() else None}
(REG / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
if result.returncode:
    raise SystemExit(result.returncode)
