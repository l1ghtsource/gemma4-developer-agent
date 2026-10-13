import argparse
import json
import signal
import subprocess
import time
from collections.abc import Callable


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
        "with o.open('https://pypi.org/pypi/pip/25.3/json',timeout=20) as r:\n"
        " assert r.status==200\n"
        " assert b'25.3' in r.read()\n"
    )
    try:
        result = subprocess.run(command, input=code, text=True, capture_output=True, timeout=40)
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


def supervise(host: str, local_port: int, remote_port: int) -> None:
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
        child = subprocess.Popen(
            [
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
                "-R",
                f"127.0.0.1:{remote_port}:127.0.0.1:{local_port}",
                host,
            ]
        )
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
    args = parser.parse_args()
    if args.host.startswith("-") or not all(
        1 <= port <= 65535 for port in (args.local_port, args.remote_port)
    ):
        parser.error("Invalid SSH host or tunnel port")
    supervise(args.host, args.local_port, args.remote_port)
