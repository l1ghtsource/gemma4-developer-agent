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
    parser = argparse.ArgumentParser(description="Launch supervised mining from a frozen PR index")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--https-proxy", help="HTTPS CONNECT proxy for API and Git downloads")
    parser.add_argument("--api-proxy", help="Separate HTTPS proxy for API requests")
    parser.add_argument(
        "--git-proxy",
        action="append",
        default=[],
        help="Git relay URL; repeat to distribute repos across independent tunnels",
    )
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--git-downloads", type=int, choices=range(1, 129), default=8)
    parser.add_argument("--max-tasks", type=int, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    active = output.parent / "active-launch.json"
    if active.exists():
        previous = json.loads(active.read_text())
        try:
            os.kill(previous["pid"], 0)
        except ProcessLookupError:
            pass
        else:
            parser.error("A miner is already active")
    command = [
        sys.executable,
        "-m",
        "scripts.data_pipeline.supervise",
        "--output",
        str(output.parent),
        "--",
        sys.executable,
        "-m",
        "scripts.data_pipeline.run",
        "mine",
        "--config",
        str(args.config.resolve()),
        "--output",
        str(output),
        "--workers",
        str(args.workers),
        "--max-tasks",
        str(args.max_tasks),
    ]
    environment = os.environ.copy()
    environment["GEMMA4_GIT_DOWNLOADS"] = str(args.git_downloads)
    if args.git_proxy:
        environment["GEMMA4_GIT_PROXIES"] = json.dumps(args.git_proxy)
    if args.https_proxy:
        for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
            environment[key] = args.https_proxy
        environment["NO_PROXY"] = "127.0.0.1,localhost"
        environment["no_proxy"] = "127.0.0.1,localhost"
    if args.api_proxy:
        environment["GEMMA4_GITHUB_API_PROXY"] = args.api_proxy
    if args.token_file:
        environment["GH_TOKEN"] = args.token_file.read_text().strip()
    diagnostic = (
        ROOT
        / ".runtime/diagnostics/data-pipeline"
        / datetime.now(UTC).strftime("launch-%Y%m%dT%H%M%S%f")
    )
    diagnostic.mkdir(parents=True)
    source = diagnostic / "implementation/src/gemma4_agent"
    source.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/gemma4_agent/__init__.py", source / "__init__.py")
    shutil.copytree(
        ROOT / "src/gemma4_agent/data_pipeline",
        source / "data_pipeline",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    environment["PYTHONPATH"] = str(source.parent) + os.pathsep + str(ROOT)
    log_path = diagnostic / "process.log"
    with log_path.open("w") as log:
        child = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    record = {
        "pid": child.pid,
        "command": command,
        "log": str(log_path),
        "started_at_utc": datetime.now(UTC).isoformat(),
        "source_hashes": {
            str(p.relative_to(diagnostic)): sha256(p.read_bytes())
            for p in sorted(source.rglob("*.py"))
        },
        "training_or_teacher_calls": False,
        "git_downloads": args.git_downloads,
        "git_proxy_count": len(args.git_proxy),
    }
    write_json(active, record)
    write_json(diagnostic / "launch.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
