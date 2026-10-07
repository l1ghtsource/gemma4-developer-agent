import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from gemma4_agent.harnesses.native_socket import SocketRelay
from gemma4_agent.harnesses.native_transport import NativeTransportError

MODEL_PORT = 39127
SERVER_PORT = 39128
SERVER_ROOT = "/opt/native-openhands"


def clone_bundle(bundle: Path, target: Path, commit: str) -> None:
    """Restore original Git objects needed by the benchmark's version and skill loaders."""
    subprocess.run(["git", "clone", "--no-checkout", str(bundle), str(target)], check=True)
    subprocess.run(["git", "checkout", "--detach", commit], cwd=target, check=True)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=target, text=True).strip()
    if actual != commit:
        raise NativeTransportError("Restored OpenHands source commit differs")


def configure_local_tokenizer() -> None:
    """Use the original token counter with local tokenizer JSON instead of a Hub fetch."""
    llm: Any = importlib.import_module("openhands.sdk.llm.llm")
    litellm = importlib.import_module("litellm")

    def load(identifier: str, *args: Any, **kwargs: Any) -> Any:
        path = Path(identifier)
        if not path.is_file():
            raise NativeTransportError("OpenHands custom tokenizer must be a local file")
        return litellm.create_tokenizer(path.read_text())

    llm.create_pretrained_tokenizer = load


def openhands_llm_config(model: str, tokenizer: Path | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "model": model,
        "base_url": f"http://127.0.0.1:{MODEL_PORT}/v1",
        "api_key": "EMPTY",
        "max_input_tokens": 32768,
    }
    if tokenizer is not None:
        result["custom_tokenizer"] = str(tokenizer)
    return result


def original_result(final: dict[str, Any], attempts: list[dict[str, Any]]) -> dict[str, Any]:
    """Retain the original aggregate choice, including native error-patch recovery."""
    metrics = [row["metrics"] for row in attempts if row.get("metrics") is not None]
    usages = [
        item["accumulated_token_usage"]
        for item in metrics
        if item.get("accumulated_token_usage") is not None
    ]
    events = [event for row in attempts for event in row.get("history") or []]
    return {
        "patch": (final.get("test_result") or {}).get("git_patch", ""),
        "error": final.get("error"),
        "native_recipe_complete": True,
        "n_tool_calls": sum(event.get("kind") == "ActionEvent" for event in events),
        "n_model_calls": sum(len(item.get("token_usages") or []) for item in metrics),
        "input_tokens": sum(usage.get("prompt_tokens", 0) for usage in usages) if usages else None,
        "output_tokens": sum(usage.get("completion_tokens", 0) for usage in usages)
        if usages
        else None,
        "max_context_tokens": None,
        "token_usage_note": "Original per-critic-attempt metrics; failed inner retries may be absent. Audited HTTP count includes all actual model requests.",
        "native_classes": {
            "agent": "openhands.sdk.Agent",
            "orchestrator": "benchmarks.swebench.run_infer.SWEBenchEvaluation",
        },
        "native_critic_attempts": len(attempts),
    }


def run_server() -> None:
    """Start the unchanged agent-server CLI with byte-preserving local socket relays."""
    model = SocketRelay(("127.0.0.1", MODEL_PORT), Path("/tmp/model.sock"))
    api = SocketRelay(Path("/tmp/agent.sock"), ("127.0.0.1", SERVER_PORT))
    model.start()
    api.start()
    Path("/tmp/agent.sock").chmod(0o666)
    try:
        configure_local_tokenizer()
        sys.argv = ["agent-server", "--host", "127.0.0.1", "--port", str(SERVER_PORT)]
        importlib.import_module("openhands.agent_server.__main__").main()
    finally:
        api.stop()
        model.stop()


class PreparedOpenHandsRuntime:
    """Create fresh, network-disabled SDK task clones for each original native retry."""

    def __init__(
        self, request: dict[str, Any], output: Path, skills: Path, tokenizer: Path | None
    ) -> None:
        self.request = request
        self.output = output
        self.skills = skills
        self.tokenizer = tokenizer
        self.image = "g4-native-openhands-" + uuid.uuid4().hex
        self.created_image = False
        self.attempts: list[dict[str, Any]] = []
        endpoint = urlsplit(request["api_base"])
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in {"127.0.0.1", "localhost"}
            or endpoint.port is None
            or endpoint.path.rstrip("/") != "/v1"
        ):
            raise NativeTransportError("OpenHands requires the local audited model endpoint")
        self.endpoint = (endpoint.hostname, endpoint.port)

    def prepare_image(self) -> str:
        container = self.request["container_id"]
        baseline = subprocess.check_output(
            ["docker", "exec", "-w", "/workspace", container, "git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
        subprocess.run(
            [
                "docker",
                "exec",
                container,
                "bash",
                "-c",
                "set -eu; rm /testbed; mkdir /testbed; cp -a /workspace/. /testbed/; "
                f"mkdir -p {SERVER_ROOT}/site {SERVER_ROOT}/connector/gemma4_agent/harnesses",
            ],
            check=True,
        )
        subprocess.run(
            [
                "docker",
                "cp",
                self.request["openhands_site"] + "/.",
                f"{container}:{SERVER_ROOT}/site",
            ],
            check=True,
        )
        for name in ("native_openhands.py", "native_transport.py", "native_socket.py"):
            subprocess.run(
                [
                    "docker",
                    "cp",
                    str(Path(__file__).with_name(name)),
                    f"{container}:{SERVER_ROOT}/connector/gemma4_agent/harnesses/{name}",
                ],
                check=True,
            )
        subprocess.run(["docker", "commit", container, self.image], check=True)
        self.created_image = True
        return baseline

    def workspace(self) -> Any:
        sdk = importlib.import_module("openhands.sdk.workspace")
        transport_dir = Path(tempfile.mkdtemp(prefix="g4oh-", dir="/tmp"))
        model = SocketRelay(transport_dir / "model.sock", self.endpoint)
        api = SocketRelay(("127.0.0.1", 0), transport_dir / "agent.sock")
        container = "g4-oh-task-" + uuid.uuid4().hex
        record: dict[str, Any] = {"container": container, "server_image": self.image}
        self.attempts.append(record)
        model.start()
        api.start()
        paths = [str(SERVER_ROOT + "/site"), str(SERVER_ROOT + "/connector")]
        bootstrap = (
            "import sys; sys.path[:0]=" + repr(paths) + "; "
            "from gemma4_agent.harnesses.native_openhands import run_server; run_server()"
        )
        command = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--network",
            "none",
            "--name",
            container,
            "--mount",
            f"type=bind,src={transport_dir},dst=/tmp",
            "--mount",
            f"type=bind,src={self.skills},dst={self.skills},readonly",
            "--env",
            "LITELLM_LOCAL_MODEL_COST_MAP=True",
            "--env",
            "HF_HUB_OFFLINE=1",
            "--env",
            "OH_CONVERSATIONS_PATH=/workspace/conversations",
            "--env",
            "OH_WORKSPACE_PATH=/workspace",
        ]
        if self.tokenizer is not None:
            command += ["--mount", f"type=bind,src={self.tokenizer},dst={self.tokenizer},readonly"]
        command += [self.image, "python", "-I", "-S", "-c", bootstrap]
        record["command"] = command

        def cleanup() -> None:
            logs = subprocess.run(["docker", "logs", container], capture_output=True, text=True)
            (self.output / f"server-{len(self.attempts):03d}.log").write_text(
                logs.stdout + logs.stderr
            )
            owner = transport_dir.stat()
            subprocess.run(
                [
                    "docker",
                    "exec",
                    container,
                    "chown",
                    "-R",
                    "-h",
                    f"{owner.st_uid}:{owner.st_gid}",
                    "/tmp",
                ],
                capture_output=True,
            )
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
            api.stop()
            model.stop()
            record["relay_errors"] = api.errors + model.errors
            shutil.rmtree(transport_dir)

        class PreparedWorkspace(sdk.RemoteWorkspace):
            def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
                try:
                    super().__exit__(exc_type, exc_value, traceback)
                finally:
                    cleanup()

        try:
            subprocess.run(command, check=True, capture_output=True)
            assert isinstance(api.address, tuple)
            host = f"http://127.0.0.1:{api.address[1]}"
            start = time.monotonic()
            while time.monotonic() - start < 120:
                try:
                    response = httpx.get(host + "/server_info", timeout=2, trust_env=False)
                    if response.status_code == 200:
                        record["server_info"] = response.json()
                        return PreparedWorkspace(host=host, working_dir="/workspace")
                except httpx.HTTPError:
                    pass
                time.sleep(0.2)
            raise NativeTransportError("OpenHands agent-server failed its startup check")
        except BaseException:
            cleanup()
            raise

    def close(self) -> None:
        (self.output / "native_workspaces.json").write_text(
            json.dumps(self.attempts, indent=2) + "\n"
        )
        if self.created_image:
            subprocess.run(["docker", "image", "rm", self.image], capture_output=True)


def run_openhands(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Invoke the complete original SWE-bench main(), including its critic and retries."""
    source = output / "benchmark-runtime"
    clone_bundle(Path(request["benchmark_bundle"]), source, request["benchmark_commit"])
    backend = source / "vendor/software-agent-sdk"
    backend.rmdir()
    clone_bundle(Path(request["sdk_bundle"]), backend, request["sdk_commit"])
    subprocess.run(["git", "submodule", "init"], cwd=source, check=True)
    cache = output / "skills-cache"
    cache.mkdir()
    clone_bundle(
        Path(request["extensions_bundle"]), cache / "public-skills", request["extensions_commit"]
    )
    os.environ["EXTENSIONS_REF"] = request["extensions_commit"]
    sys.path.insert(0, str(source))
    configure_local_tokenizer()
    skills_module: Any = importlib.import_module("openhands.sdk.skills.skill")
    original_cache = skills_module.get_skills_cache_dir
    skills_module.get_skills_cache_dir = lambda: cache
    tokenizer = None
    if request.get("tokenizer_path"):
        tokenizer = output / "model-tokenizer.json"
        shutil.copyfile(request["tokenizer_path"], tokenizer)
    llm_config = output / "llm.json"
    llm_config.write_text(
        json.dumps(openhands_llm_config(request["model_name"], tokenizer), indent=2) + "\n"
    )
    runtime = PreparedOpenHandsRuntime(request, output, cache, tokenizer)
    original_cwd = Path.cwd()
    proxy_bypass = {key: os.environ.get(key) for key in ("NO_PROXY", "no_proxy")}
    for key, value in proxy_bypass.items():
        os.environ[key] = ",".join(filter(None, [value, "localhost", "127.0.0.1", "::1"]))
    try:
        prepared_base = runtime.prepare_image()
        os.chdir(source)
        module: Any = importlib.import_module("benchmarks.swebench.run_infer")
        models = importlib.import_module("benchmarks.utils.models")
        evaluators: list[Any] = []

        class PreparedEvaluation(module.SWEBenchEvaluation):
            def model_post_init(self, context: Any) -> None:
                super().model_post_init(context)
                evaluators.append(self)

            def prepare_instances(self) -> list[Any]:
                return [
                    models.EvalInstance(
                        id=request["instance_id"],
                        data={
                            "instance_id": request["instance_id"],
                            "repo": request["repo"],
                            "problem_statement": request["problem_statement"],
                            "base_commit": prepared_base,
                        },
                    )
                ]

            def prepare_workspace(self, instance: Any, **kwargs: Any) -> Any:
                return runtime.workspace()

        original_evaluator = module.SWEBenchEvaluation
        module.SWEBenchEvaluation = PreparedEvaluation
        original_argv = sys.argv
        sys.argv = [
            "swebench-infer",
            str(llm_config),
            "--dataset",
            "gemma4-local-dev",
            "--workspace",
            "docker",
            "--num-workers",
            "1",
            "--output-dir",
            str(output / "recipe"),
        ]
        try:
            module.main()
        finally:
            module.SWEBenchEvaluation = original_evaluator
            sys.argv = original_argv
        if len(evaluators) != 1:
            raise NativeTransportError("OpenHands did not construct one native evaluation")
        evaluator = evaluators[0]
        final = [
            json.loads(line)
            for line in Path(evaluator.output_path).read_text().splitlines()
            if line.strip()
        ]
        if len(final) != 1 or final[0]["instance_id"] != request["instance_id"]:
            raise NativeTransportError("OpenHands did not emit one original aggregated output")
        attempts = [
            json.loads(line)
            for path in Path(evaluator.metadata.eval_output_dir).glob(
                "output.critic_attempt_*.jsonl"
            )
            for line in path.read_text().splitlines()
            if line.strip()
        ]
        (output / "trajectory.json").write_text(json.dumps(attempts, indent=2) + "\n")
        skills = skills_module.load_public_skills()
        (output / "loaded_skills.json").write_text(
            json.dumps([skill.name for skill in skills], indent=2) + "\n"
        )
        return {
            **original_result(final[0], attempts),
            "prepared_base_commit": prepared_base,
            "native_workspace_attempts": len(runtime.attempts),
            "public_skills_count": len(skills),
        }
    finally:
        os.chdir(original_cwd)
        for key, value in proxy_bypass.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        skills_module.get_skills_cache_dir = original_cache
        runtime.close()
