import gzip
import hashlib
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.training.rl_artifacts import retire_previous_optimizer, write_batch_once
from gemma4_agent.training.rl_batch import load_capture_index
from gemma4_agent.training.rl_capture import capture_server, verify_served_policy
from gemma4_agent.training.rl_online import checkpoint_digest, run_online
from gemma4_agent.training.rl_rollout import Episode
from gemma4_agent.training.storage import check_ipc_path, check_working_storage


class NativeRL:
    """Bind exact-token online RL to the existing frozen NativeSandbox pool."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.runtime = Path(config["native_runtime"]).resolve()
        self.workspace = Path(config["workspace"]).resolve()
        if not self.runtime.is_relative_to(self.workspace):
            raise ValueError("Native runtime must be our own data-backed copy")
        if config["gpus"] != [4, 5, 6, 7]:
            raise ValueError("Only the user-allocated GPUs4-7 may be used")
        self.plan = json.loads(Path(config["native_plan"]).read_text())
        if (
            hashlib.sha256(Path(config["native_plan"]).read_bytes()).hexdigest()
            != config["native_plan_sha256"]
        ):
            raise ValueError("Native data/source registration changed")
        manifest = Path(config["native_source"])
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != config["native_source_sha256"]:
            raise ValueError("Native source manifest changed")
        for name, expected in json.loads(manifest.read_text()).items():
            if hashlib.sha256((self.runtime / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Native source changed: {name}")
        self.tasks: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for group in self.plan["stages"]["andrey1752"]:
            if (
                hashlib.sha256((self.runtime / group["tasks"]).read_bytes()).hexdigest()
                != group["sha256"]
            ):
                raise ValueError("Training task source changed")
            for line in (self.runtime / group["tasks"]).read_text().splitlines():
                task = json.loads(line)
                if task["instance_id"] in self.tasks:
                    raise ValueError("Duplicate training task")
                self.tasks[task["instance_id"]] = task, group
        validation_path = self.runtime / self.plan["validation"]["tasks"]
        if (
            hashlib.sha256(validation_path.read_bytes()).hexdigest()
            != self.plan["validation"]["sha256"]
        ):
            raise ValueError("Validation task source changed")
        validation = {
            json.loads(line)["instance_id"] for line in validation_path.read_text().splitlines()
        }
        if validation & self.tasks.keys() or len(self.tasks) != 1752:
            raise ValueError("Inherited train/validation split changed")
        self.environment = os.environ | json.loads(Path(config["environment"]).read_text())
        self.environment.update(
            POOL_ROOT=str(self.runtime),
            SFT_LOG_REQUESTS="1",
            STAND_EPOCH="v29lora",
            SWE_L4_PACE="virtual",
            SWE_L4_PACE_FACTOR="1.0",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.environment["PYTHONPATH"] = str(Path(config["project_root"]) / "src")
        self.servers: list[subprocess.Popen[Any]] = []
        self.children: list[subprocess.Popen[Any]] = []
        self.proxies: list[Any] = []
        self.policy: str | None = None
        self.actor: Path | None = None
        self.serial = 0
        self.optimizer_state = config.get("optimizer_state")

    def command(
        self,
        argv: list[str],
        log: Path,
        env: dict[str, str] | None = None,
        allowed: tuple[int, ...] = (0,),
        cwd: Path | None = None,
    ) -> None:
        with log.open("x") as stream:
            result = subprocess.Popen(
                argv,
                cwd=cwd or self.runtime,
                env=env or self.environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.children.append(result)
        while result.poll() is None:
            if shutil.disk_usage(self.environment["TMPDIR"]).free < 40 * 2**30:
                os.killpg(result.pid, signal.SIGTERM)
                raise RuntimeError("Data volume crossed40GiB reserve; stop without retry")
            time.sleep(2)
        if result.returncode not in allowed:
            raise RuntimeError(f"Native phase failed with exit{result.returncode}: {log}")

    def close(self) -> None:
        for proxy in self.proxies:
            proxy.shutdown()
            proxy.server_close()
        self.proxies.clear()
        owned = [*self.servers, *self.children]
        for process in owned:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in owned:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        self.servers.clear()
        self.children.clear()
        # Native evaluators start detached sessions: match this exact new runtime.
        for process in Path("/proc").glob("[0-9]*"):
            try:
                if process.stat().st_uid != os.getuid():
                    continue
                argv = process.joinpath("cmdline").read_bytes().split(b"\0")
                if not any(arg.endswith(b"scripts/swegemma_eval.py") for arg in argv):
                    continue
                if ("POOL_ROOT=" + str(self.runtime)).encode() not in process.joinpath(
                    "environ"
                ).read_bytes().split(b"\0"):
                    continue
                pid = int(process.name)
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
            except (FileNotFoundError, ProcessLookupError):
                continue
        self.policy = None

    def reload(self, checkpoint: Path) -> str:
        digest = checkpoint_digest(checkpoint)
        if digest == self.policy and all(p.poll() is None for p in self.servers):
            return digest
        self.close()
        deadline = time.monotonic() + 120
        while True:
            used = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                text=True,
            )
            if all(
                int(line.split(",")[1]) < 1000
                for line in used.splitlines()
                if int(line.split(",")[0]) in self.config["gpus"]
            ):
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Allocated GPUs are occupied; never stop an unowned process")
            time.sleep(2)
        check_working_storage(
            self.workspace,
            {"runtime": self.runtime, "native": Path(self.environment["TMPDIR"])},
            40 * 2**30,
        )
        self.actor = self.runtime / "agents" / f"exact-rl-{self.serial:04d}"
        self.actor.mkdir()
        source = Path(self.config["actor_template"])
        for name in (
            "agent.yaml",
            "eval_config.yaml",
            "prompts/system.md",
            "configs/sampling.yaml",
        ):
            target = self.actor / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
        agent = yaml.safe_load((self.actor / "agent.yaml").read_text().replace("!include ", ""))
        # Preserve the actual include syntax and every prompt/tool byte.
        text = (self.actor / "agent.yaml").read_text()
        (self.actor / "agent.yaml").write_text(
            text.replace(f"adapter: {agent['adapter']}", "adapter: policy")
        )
        sample = yaml.safe_load((self.actor / "configs/sampling.yaml").read_text())
        sample["top_p"] = 1.0
        (self.actor / "configs/sampling.yaml").write_text(yaml.safe_dump(sample, sort_keys=False))
        adapter = self.actor / "adapters/policy"
        shutil.copytree(checkpoint, adapter)
        if checkpoint_digest(adapter) != digest:
            raise ValueError("Copied serving adapter differs from the trained checkpoint")
        ports = self.config["server_ports"]
        for gpu, port in zip(self.config["gpus"], ports, strict=True):
            ipc = Path(self.config["ipc"]) / f"r{self.serial}p{port}"
            check_ipc_path(ipc)
            ipc.mkdir(parents=True, exist_ok=False)
            env = self.environment | {
                "GPUS": str(gpu),
                "TP": "1",
                "PORT": str(port),
                "MODEL": self.config["base"],
                "LORA_MODULES": f"policy={adapter}",
                "LORA_ARGS": "--logprobs-mode processed_logprobs --generation-config vllm",
                "MAX_SEQS": "24",
                "MEM_UTIL": "0.88",
                "VLLM_RPC_BASE_PATH": str(ipc),
            }
            with (self.runtime / "logs" / f"{self.actor.name}-server-{gpu}.log").open(
                "x"
            ) as stream:
                process = subprocess.Popen(
                    ["bash", "serve/serve_gemma.sh"],
                    cwd=self.runtime,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            self.servers.append(process)
        deadline = time.monotonic() + 1200
        for port, process in zip(ports, self.servers, strict=True):
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Owned serving failed before exact-policy reload")
                try:
                    if (
                        verify_served_policy(f"http://127.0.0.1:{port}", "policy", adapter)
                        == digest
                    ):
                        break
                except (OSError, ValueError, RuntimeError):
                    pass
                # httpx transport errors also need readiness polling, not inference retries.
                except Exception as error:
                    if type(error).__module__.split(".")[0] != "httpx":
                        raise
                time.sleep(2)
        self.policy = digest
        identities = []
        for gpu, process in zip(self.config["gpus"], self.servers, strict=True):
            proc = Path(f"/proc/{process.pid}")
            args = proc.joinpath("cmdline").read_bytes().split(b"\0")
            if proc.stat().st_uid != os.getuid() or b"processed_logprobs" not in args:
                raise ValueError("Serving identity/logprob mode was not actually propagated")
            if f"CUDA_VISIBLE_DEVICES={gpu}".encode() not in proc.joinpath(
                "environ"
            ).read_bytes().split(b"\0"):
                raise ValueError("Serving process uses an undeclared GPU")
            identities.append(
                {
                    "pid": process.pid,
                    "start_ticks": proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19],
                    "argv": [x.decode() for x in args if x],
                }
            )
        (self.runtime / "logs" / f"{self.actor.name}-serving-ready.json").write_text(
            json.dumps({"policy_sha256": digest, "processes": identities}, indent=2)
        )
        self.serial += 1
        return digest

    def collect(self, checkpoint: Path, tasks: list[str], output: Path) -> list[Episode]:
        if self.actor is None or self.policy != checkpoint_digest(checkpoint):
            raise ValueError("Collector is not serving the current checkpoint")
        output.mkdir()
        collection = hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:12]
        for number, port in enumerate(self.config["proxy_ports"]):
            proxy = capture_server(
                "127.0.0.1",
                port,
                f"http://127.0.0.1:{self.config['server_ports'][number]}",
                "policy",
                self.actor / "adapters/policy",
                output / f"captures-{number}",
                compress=self.config.get("compress_captures", False),
            )
            self.proxies.append(proxy)
            threading.Thread(target=proxy.serve_forever, daemon=True).start()
        python = str(self.runtime / ".venv-v29/bin/python")
        models = self.runtime / "agents" / f"models-{self.actor.name}"
        self.command(
            [
                python,
                "scripts/ext/make_models_yaml.py",
                "--ports",
                " ".join(map(str, self.config["proxy_ports"])),
                "--adapter",
                "policy",
                "--glm-port",
                "0",
                "--out-dir",
                str(models),
            ],
            output / "models.log",
        )
        transport = output / "transport-map.json"
        transport.write_text(
            json.dumps(
                dict(zip(self.config["proxy_ports"], self.config["server_ports"], strict=True))
            )
        )
        groups: dict[str, list[dict[str, Any]]] = {}
        for task_id in tasks:
            task, group = self.tasks[task_id]
            groups.setdefault(group["name"], []).append(task)
        runs = []
        for group_name, rows in groups.items():
            group = self.tasks[rows[0]["instance_id"]][1]
            taskfile = output / f"{group_name}.jsonl"
            taskfile.write_text("".join(json.dumps(row) + "\n" for row in rows))
            names = [
                f"{self.actor.name}-{collection}-{group_name}-k{k}"
                for k in range(self.config.get("group_size", 4))
            ]
            specs = [f"{self.actor}={name}" for name in names]
            env = self.environment | {
                "SWE_EXT_LOCKS": group["locks"],
                "SANDBOX_PYTHON": self.config["sandbox_pythons"][group["python"]],
            }
            if group.get("scm"):
                env["SWE_SCM_SCOPED"] = "1"
            else:
                env.pop("SWE_SCM_SCOPED", None)
            self.command(
                [python, "scripts/ext/graph_stubs.py", "--tasks", str(taskfile), *specs],
                output / f"{group_name}-stubs.log",
                env,
            )
            self.command(
                [
                    python,
                    "-m",
                    "scripts.training.native_pool",
                    "--runtime",
                    str(self.runtime),
                    "--transport-map",
                    str(transport),
                    "--",
                    "--tasks",
                    str(taskfile),
                    "--tag",
                    self.actor.name + group_name,
                    "--ports",
                    " ".join(map(str, self.config["proxy_ports"])),
                    "--workers",
                    "24",
                    "--max-total",
                    str(self.config.get("max_total_node_evals", 24)),
                    "--snapshots-dir",
                    group["snapshots"],
                    "--models-dir",
                    str(models),
                    "--retries",
                    "0",
                    *specs,
                ],
                output / f"{group_name}-pool.log",
                env,
                (0, 3),
                cwd=Path(self.config["project_root"]),
            )
            runs.extend(self.runtime / "results" / name for name in names)
        for proxy in self.proxies:
            proxy.shutdown()
            proxy.server_close()
        self.proxies.clear()
        index = load_capture_index(list(output.glob("captures-*/*.json*")), self.policy)
        # The exact inherited NativeSandbox classifier, not row.error => infra.
        sys.path.insert(0, str(self.runtime / "sft"))
        metrics = importlib.import_module("pilot_metrics")
        episodes = []
        for run in runs:
            for line in (run / "task_results.jsonl").read_text().splitlines():
                row = json.loads(line)
                turns = []
                journal = run / "journal" / f"{row['instance_id']}.jsonl.gz"
                if journal.exists():
                    with gzip.open(journal, "rt") as stream:
                        for entry in map(json.loads, stream):
                            if entry.get("kind") == "agent" and entry.get("response"):
                                identity = entry["response"]["raw"]["id"]
                                if identity not in index:
                                    raise ValueError(
                                        "Native actor journal has no exact physical capture"
                                    )
                                turns.append(index[identity])
                infra = bool(metrics.infra_kind(row))
                episodes.append(
                    Episode(
                        row["instance_id"],
                        run.name + "/" + row["instance_id"],
                        self.policy,
                        None if infra else bool(row["resolved"]),
                        infra,
                        tuple(turns),
                    )
                )
        return episodes

    def update(self, checkpoint: Path, batch: dict[str, Any], output: Path) -> Path:
        self.close()
        config = {
            **self.config,
            "checkpoint": str(checkpoint),
            "optimizer_state": self.optimizer_state,
        }
        config_path, batch_path = (
            output.with_suffix(".config.json"),
            output.parent / "batch.json",
        )
        config_path.write_text(json.dumps(config))
        write_batch_once(batch_path, batch)
        argv = [
            str(self.runtime / "train/.venv/bin/python"),
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=4",
            "--master_port",
            "29625",
            "-m",
            "scripts.training.rl",
            "update",
            "--config",
            str(config_path),
            "--batch",
            str(batch_path),
            "--output",
            str(output),
        ]
        self.command(
            argv,
            output.with_suffix(".log"),
            self.environment | {"CUDA_VISIBLE_DEVICES": "4,5,6,7"},
            cwd=Path(self.config["project_root"]),
        )
        if self.config.get("optimizer_retention", "all") == "latest":
            retire_previous_optimizer(
                Path(self.optimizer_state) if self.optimizer_state else None,
                output,
                Path(self.config["output"]),
            )
        self.optimizer_state = str(output / "optimizer.pt")
        return output / "adapter"

    def evaluate(self, checkpoint: Path, output: Path) -> None:
        if self.actor is None or self.policy != checkpoint_digest(checkpoint):
            raise ValueError("Validation is not using the declared checkpoint")
        output.mkdir()
        group = self.plan["validation"]
        taskfile = self.runtime / group["tasks"]
        if group.get("sha256"):
            import hashlib

            if hashlib.sha256(taskfile.read_bytes()).hexdigest() != group["sha256"]:
                raise ValueError("Validation bytes changed")
        python = str(self.runtime / ".venv-v29/bin/python")
        name = self.actor.name + "-" + output.name
        models = self.runtime / "agents" / (name + "-models")
        self.command(
            [
                python,
                "scripts/ext/make_models_yaml.py",
                "--ports",
                " ".join(map(str, self.config["server_ports"])),
                "--adapter",
                "policy",
                "--glm-port",
                "0",
                "--out-dir",
                str(models),
            ],
            output / "models.log",
        )
        env = self.environment | {
            "SWE_EXT_LOCKS": group["locks"],
            "SANDBOX_PYTHON": self.config["sandbox_pythons"][group["python"]],
        }
        env.pop("SWE_SCM_SCOPED", None)
        spec = f"{self.actor}={name}"
        self.command(
            [python, "scripts/ext/graph_stubs.py", "--tasks", str(taskfile), spec],
            output / "stubs.log",
            env,
        )
        self.command(
            [
                python,
                "scripts/ext/run_pool.py",
                "--tasks",
                str(taskfile),
                "--tag",
                name,
                "--ports",
                " ".join(map(str, self.config["server_ports"])),
                "--workers",
                "24",
                "--max-total",
                str(self.config.get("max_total_node_evals", 24)),
                "--snapshots-dir",
                group["snapshots"],
                "--models-dir",
                str(models),
                "--retries",
                "0",
                spec,
            ],
            output / "pool.log",
            env,
            (0, 3),
        )
        rows = [
            json.loads(line)
            for line in (self.runtime / "results" / name / "task_results.jsonl")
            .read_text()
            .splitlines()
        ]
        expected = {json.loads(line)["instance_id"] for line in taskfile.read_text().splitlines()}
        if len(rows) != len(expected) or {row["instance_id"] for row in rows} != expected:
            raise ValueError("Validation has missing or duplicate outcomes")
        (output / "completed.json").write_text(
            json.dumps(
                {
                    "checkpoint_sha256": self.policy,
                    "n_tasks": len(rows),
                    "solved": sum(bool(row["resolved"]) for row in rows),
                    "result_path": str(self.runtime / "results" / name),
                },
                indent=2,
            )
        )


def run_native_online(config: dict[str, Any]) -> Path:
    runner = NativeRL(config)
    try:
        return run_online(
            Path(config["checkpoint"]),
            config["task_batches"],
            Path(config["output"]),
            runner.collect,
            runner.update,
            runner.reload,
            config.get("group_size", 4),
            config.get("max_tasks_per_update", 16),
            runner.evaluate,
            config.get("evaluation_every", 8),
        )
    finally:
        runner.close()
