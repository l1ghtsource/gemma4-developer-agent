import argparse
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import List, Optional


def record_source_files(workspace: Path, inventory: Path) -> None:
    inventory.write_text(
        json.dumps(
            [str(path.relative_to(workspace)) for path in workspace.rglob("*") if path.is_file()]
        )
    )


def preserve_derived_assets(workspace: Path, inventory: Path, destination: Path) -> None:
    original = set(json.loads(inventory.read_text()))
    with tarfile.open(destination, "w:gz") as archive:
        for path in sorted(workspace.rglob("*")):
            relative = path.relative_to(workspace)
            if (
                not path.is_file()
                or path.is_symlink()
                or str(relative) in original
                or any(part.startswith(".") or part == "__pycache__" for part in relative.parts)
                or path.suffix == ".pyc"
            ):
                continue
            archive.add(path, arcname=str(relative), recursive=False)


def restore_derived_assets(workspace: Path, source: Path) -> None:
    if not source.exists():
        return
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            destination = workspace / member.name
            if os.path.commonpath([str(destination.resolve()), str(workspace.resolve())]) != str(
                workspace.resolve()
            ):
                raise ValueError("Derived build asset escapes the workspace")
            if destination.exists():
                raise ValueError("Derived build asset would overwrite snapshot source")
        archive.extractall(workspace, filter="data")


def run_stage(
    source: Path,
    output: Path,
    stage: str,
    pytest_args: List[str],
    prepare_commands: Optional[List[List[str]]] = None,
    base_pytest_args: Optional[List[str]] = None,
    services: Optional[List[str]] = None,
) -> int:
    workspace = Path("/workspace")
    workspace.mkdir(exist_ok=True)
    with tarfile.open(source / "snapshot.tgz") as archive:
        archive.extractall(workspace, filter="data")
    restore_derived_assets(workspace, Path("/opt/base-build-assets.tgz"))
    start_services(services or [])
    for command in prepare_commands or []:
        subprocess.run(command, cwd=workspace, check=True)
    for name in (
        ["patch.diff", "test_patch.diff"]
        if stage == "gold"
        else ["test_patch.diff"]
        if stage == "test_only"
        else []
    ):
        subprocess.run(["git", "apply", "--check", str(source / name)], cwd=workspace, check=True)
        subprocess.run(["git", "apply", str(source / name)], cwd=workspace, check=True)
    output.mkdir(exist_ok=True)
    result = subprocess.run(
        [
            "python",
            "-m",
            "pytest",
            *(base_pytest_args if stage == "base" and base_pytest_args else pytest_args),
            "-q",
            "--basetemp",
            tempfile.mkdtemp(prefix=".gemma4-pytest-", dir=workspace),
            "-o",
            "addopts=",
            "-o",
            "junit_family=legacy",
            f"--junitxml={output / 'junit.xml'}",
        ],
        cwd=workspace,
        check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return result.returncode


def start_services(services: List[str]) -> None:
    for service in dict.fromkeys(services):
        if service == "redis":
            subprocess.run(
                [
                    "redis-server",
                    "--bind",
                    "127.0.0.1",
                    "--port",
                    "6379",
                    "--dir",
                    "/tmp",
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                    "--daemonize",
                    "yes",
                ],
                check=True,
            )
            subprocess.run(["redis-cli", "-h", "127.0.0.1", "ping"], check=True)
        elif service == "postgresql":
            if os.geteuid() == 0:
                raise ValueError("PostgreSQL verification requires runtime_user=postgres")
            binaries = sorted(Path("/usr/lib/postgresql").glob("*/bin/initdb"))
            if not binaries:
                raise ValueError("PostgreSQL server binaries are not installed")
            bindir = binaries[-1].parent
            data = "/tmp/miner-postgres"
            subprocess.run(
                [str(Path(bindir) / "initdb"), "-D", data, "-A", "trust", "--no-locale"], check=True
            )
            subprocess.run(
                [
                    str(Path(bindir) / "pg_ctl"),
                    "-D",
                    data,
                    "-l",
                    "/tmp/postgres.log",
                    "-o",
                    "-h 127.0.0.1 -k /tmp -p 5432",
                    "-w",
                    "start",
                ],
                check=True,
            )
        else:
            raise ValueError("Unsupported offline test service: " + service)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one fresh offline verification stage")
    parser.add_argument("stage", choices=["base", "test_only", "gold"])
    parser.add_argument("pytest_args")
    parser.add_argument("prepare_commands", nargs="?", default="[]")
    parser.add_argument("base_pytest_args", nargs="?", default="[]")
    parser.add_argument("services", nargs="?", default="[]")
    args = parser.parse_args()
    raise SystemExit(
        run_stage(
            Path("/input"),
            Path("/output"),
            args.stage,
            json.loads(args.pytest_args),
            json.loads(args.prepare_commands),
            json.loads(args.base_pytest_args),
            json.loads(args.services),
        )
    )
