import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from gemma4_agent.data_pipeline.models import sha256, write_json
from scripts import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch a resumable CPU GitHub dataset crawl")
    parser.add_argument("--output", type=Path, default=Path("data/pipelines/github-scale-v1"))
    parser.add_argument("--pr-limit", type=int, default=100)
    parser.add_argument("--max-tasks", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()
    if args.pr_limit < 1 or args.max_tasks < 1:
        parser.error("Positive PR and normalization budgets are required")
    output = args.output.resolve()
    active = output / "active-launch.json"
    if active.exists():
        previous = json.loads(active.read_text())
        try:
            os.kill(previous["pid"], 0)
        except ProcessLookupError:
            pass
        else:
            parser.error("A crawl is already active for this output directory")
    diagnostic = (
        ROOT
        / ".runtime/diagnostics/data-pipeline"
        / ("launch-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f"))
    )
    source = diagnostic / "implementation/src/gemma4_agent"
    source.mkdir(parents=True)
    package = ROOT / "src/gemma4_agent"
    shutil.copyfile(package / "__init__.py", source / "__init__.py")
    shutil.copytree(
        package / "data_pipeline",
        source / "data_pipeline",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    frozen_config = diagnostic / "configs"
    frozen_config.mkdir()
    for name in ("discovery.json", "pilot.json"):
        shutil.copyfile(ROOT / "configs/data_pipeline" / name, frozen_config / name)
    command = [
        sys.executable,
        "-m",
        "scripts.data_pipeline.run",
        "build",
        "--config",
        str(frozen_config / "pilot.json"),
        "--discovery-config",
        str(frozen_config / "discovery.json"),
        "--output",
        str(output),
        "--pr-limit",
        str(args.pr_limit),
        "--max-tasks",
        str(args.max_tasks),
        "--workers",
        str(args.workers),
    ]
    command = [
        sys.executable,
        "-m",
        "scripts.data_pipeline.supervise",
        "--output",
        str(output),
        "--",
        *command,
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source.parent) + os.pathsep + str(ROOT)
    with (diagnostic / "process.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
        )
    record = {
        "pid": process.pid,
        "command": command,
        "output": str(output),
        "log": str(diagnostic / "process.log"),
        "started_at_utc": datetime.now(UTC).isoformat(),
        "source_hashes": {
            str(path.relative_to(diagnostic)): sha256(path.read_bytes())
            for path in sorted(source.rglob("*.py"))
        },
        "training_or_teacher_calls": False,
    }
    write_json(diagnostic / "launch.json", record)
    write_json(output / "active-launch.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
