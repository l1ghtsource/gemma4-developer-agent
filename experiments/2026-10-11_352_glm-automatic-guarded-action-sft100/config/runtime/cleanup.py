import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

experiment = Path(sys.argv[1])
server = json.loads((experiment / "config/runtime/server.json").read_text())
daemon = json.loads((experiment / "config/runtime/native-docker.json").read_text())
report = {"dataset_completed_before_cleanup": True, "server_released": False, "daemon_stopped": False}


def docker(host, *arguments):
    return subprocess.run(["docker", "--host", host, *arguments], capture_output=True, text=True, check=True).stdout


try:
    pid = server["pid"]
    process = Path("/proc") / str(pid)
    if process.exists():
        command = process.joinpath("cmdline").read_bytes()
        environment = dict(item.split(b"=", 1) for item in process.joinpath("environ").read_bytes().split(b"\0") if b"=" in item)
        assert b"vllm" in command and b"9590" in command and b"glm-5-3-flash" in command
        assert environment[b"CUDA_VISIBLE_DEVICES"] == b"4,5,6,7" and os.getpgid(pid) == pid
        os.killpg(pid, signal.SIGTERM)
        for _ in range(30):
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                report["server_released"] = True
                break
            time.sleep(1)
    else:
        report["server_released"] = True
    running = docker(daemon["docker_host"], "ps", "-q").strip()
    assert not running, "Owned native daemon still has running task containers"
    current = json.loads(docker("unix:///var/run/docker.sock", "inspect", daemon["container_id"]))[0]
    assert current["Config"]["Labels"]["gemma4.teacher.daemon.owner"] == "scalable-v6"
    assert current["Id"] == daemon["container_id"]
    docker("unix:///var/run/docker.sock", "stop", daemon["container_id"])
    report["daemon_stopped"] = True
except Exception as exc:
    report["error"] = type(exc).__name__ + ": " + str(exc)
report["gpu_snapshot"] = subprocess.run([
    "nvidia-smi", "--id=4,5,6,7", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"
], capture_output=True, text=True).stdout
(experiment / "artifacts/runtime-cleanup.json").write_text(json.dumps(report, indent=2) + "\n")
state_path = experiment.parents[1] / ".runtime/diagnostics/teacher-factory/20261011/scalable-state.json"
state = json.loads(state_path.read_text())
assert state["experiment"] == experiment.name
state["runtime_resources_released"] = report["server_released"] and report["daemon_stopped"]
state_path.write_text(json.dumps(state, indent=2) + "\n")
print(json.dumps(report))
