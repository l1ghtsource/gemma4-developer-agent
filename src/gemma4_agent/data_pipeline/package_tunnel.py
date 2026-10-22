import argparse
import json
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import PurePosixPath


def probe(host: str, remote_port: int) -> bool:
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        host,
        "python3 -",
    ]
    code = (
        "import urllib.request\n"
        f"p=urllib.request.ProxyHandler({{'https':'http://127.0.0.1:{remote_port}'}})\n"
        "o=urllib.request.build_opener(p)\n"
        "with o.open('https://pypi.org/pypi/pip/25.3/json',timeout=45) as r:\n"
        " assert r.status==200\n"
        " assert b'25.3' in r.read()\n"
    )
    try:
        result = subprocess.run(command, input=code, text=True, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def monitor(
    child: subprocess.Popen[bytes], health: Callable[[], bool], *, interval: float = 60
) -> str:
    failures = 0
    while child.poll() is None:
        try:
            child.wait(timeout=interval)
            return "ssh_exited"
        except subprocess.TimeoutExpired:
            pass
        if health():
            failures = 0
        else:
            failures += 1
            print(
                json.dumps({"event": "package_tunnel_probe_failed", "consecutive": failures}),
                flush=True,
            )
            if failures >= 3:
                return "unhealthy_tunnel"
    return "ssh_exited"


def tunnel_command(
    host: str, local_port: int, remote_port: int, remote_socket: str | None = None
) -> list[str]:
    command = [
        "ssh",
        "-o",
        "IPQoS=none",
        "-N",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
    ]
    if remote_socket:
        command += ["-o", "StreamLocalBindUnlink=yes", "-o", "StreamLocalBindMask=0177"]
    target = remote_socket or f"127.0.0.1:{remote_port}"
    return [*command, "-R", f"{target}:127.0.0.1:{local_port}", host]


def prepare_remote_socket(host: str, remote_socket: str) -> bool:
    code = (
        "import os,pathlib,stat\n"
        f"p=pathlib.Path({remote_socket!r})\n"
        "parent=p.parent.lstat()\n"
        "assert stat.S_ISDIR(parent.st_mode) and parent.st_uid==os.getuid()\n"
        "assert parent.st_mode & 0o077 == 0\n"
        "try:\n"
        " s=p.lstat()\n"
        "except FileNotFoundError:\n"
        " pass\n"
        "else:\n"
        " assert stat.S_ISSOCK(s.st_mode) and s.st_uid==os.getuid()\n"
        " p.unlink()\n"
    )
    try:
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "python3 -"],
            input=code,
            text=True,
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def supervise(
    host: str, local_port: int, remote_port: int, remote_socket: str | None = None
) -> None:
    stopped = False
    child: subprocess.Popen[bytes] | None = None

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not stopped:
        if remote_socket and not prepare_remote_socket(host, remote_socket):
            print(json.dumps({"event": "package_socket_prepare_failed"}), flush=True)
            time.sleep(5)
            continue
        if stopped:
            break
        child = subprocess.Popen(tunnel_command(host, local_port, remote_port, remote_socket))
        reason = monitor(child, lambda: probe(host, remote_port))
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        print(json.dumps({"event": "package_tunnel_restart", "reason": reason}), flush=True)
        if not stopped:
            time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Maintain the miner package tunnel with remote health probes"
    )
    parser.add_argument("--host", default="stage-h200-node2")
    parser.add_argument("--local-port", type=int, default=18094)
    parser.add_argument("--remote-port", type=int, default=29199)
    parser.add_argument(
        "--remote-socket",
        help="Reconnect through a private remote Unix socket; remote-port is its TCP relay health port",
    )
    args = parser.parse_args()
    if args.host.startswith("-") or not all(
        1 <= port <= 65535 for port in (args.local_port, args.remote_port)
    ):
        parser.error("Invalid SSH host or tunnel port")
    if args.remote_socket and (
        not PurePosixPath(args.remote_socket).is_absolute()
        or ".." in PurePosixPath(args.remote_socket).parts
        or any(value in args.remote_socket for value in (":", "\n", "\r"))
    ):
        parser.error("Remote socket must be an absolute path without traversal or delimiters")
    supervise(args.host, args.local_port, args.remote_port, args.remote_socket)
