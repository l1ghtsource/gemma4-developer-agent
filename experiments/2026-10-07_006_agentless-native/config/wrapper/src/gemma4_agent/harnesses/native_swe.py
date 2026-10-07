import asyncio
import copy
import hashlib
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from gemma4_agent.harnesses.native_transport import NativeTransportError


def attach_rex(request: dict[str, Any]) -> tuple[Any, Path]:
    """Attach the original ReX client/server using a Unix socket in the SDK sandbox."""
    remote: Any = importlib.import_module("swerex.runtime.remote")
    deployment_module = importlib.import_module("swerex.deployment.remote")
    container = request["container_id"]
    mounts = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]["Mounts"]
    temporary = next(Path(mount["Source"]) for mount in mounts if mount["Destination"] == "/tmp")
    link_dir = Path(tempfile.mkdtemp(prefix="g4rex-", dir="/tmp"))
    socket_path = link_dir / "rex.sock"
    socket_path.symlink_to(temporary / "rex.sock")
    subprocess.run(
        ["docker", "cp", request["rex_site"], container + ":/opt/native-rex"], check=True
    )
    subprocess.run(
        ["docker", "cp", request["tool_wheels"], container + ":/opt/native-tool-wheels"],
        check=True,
    )
    server_code = (
        "import os,sys; sys.path.insert(0,'/opt/native-rex'); "
        "os.environ.pop('PYTHONPATH',None); "
        "import swerex.server as server; import uvicorn; "
        "uvicorn.run(server.app,uds='/tmp/rex.sock',log_level='warning')"
    )
    subprocess.run(
        [
            "docker",
            "exec",
            "-d",
            "-w",
            "/opt/native-rex",
            container,
            "bash",
            "-c",
            "exec python -c " + shlex.quote(server_code) + " > /tmp/rex.log 2>&1",
        ],
        check=True,
    )
    aiohttp = remote.aiohttp
    transport = SimpleNamespace(**vars(aiohttp))
    transport.TCPConnector = lambda **kwargs: aiohttp.UnixConnector(path=str(socket_path), **kwargs)
    remote.aiohttp = transport

    class AttachedRemoteDeployment(deployment_module.RemoteDeployment):
        async def is_alive(self, *, timeout: float | None = None) -> Any:
            return await self.runtime.is_alive(timeout=timeout)

    deployment = AttachedRemoteDeployment(host="http://localhost", port=None, auth_token="")
    try:
        asyncio.run(deployment.start())
        asyncio.run(deployment.runtime.wait_until_alive(timeout=60))
    except Exception as error:
        log = subprocess.run(
            ["docker", "exec", container, "cat", "/tmp/rex.log"],
            capture_output=True,
            text=True,
        )
        shutil.rmtree(link_dir)
        raise NativeTransportError(
            f"ReX startup failed: {error}\nServer log:\n{log.stdout}\n{log.stderr}"
        ) from error
    return deployment, link_dir


def run_swe(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Use the original SWE-agent, ToolHandler, history, editor, review and submit policy."""
    source = Path(request["source"])
    sys.path.insert(0, str(source))
    os.environ["SWE_AGENT_CONFIG_DIR"] = str(source / "config")
    agents = importlib.import_module("sweagent.agent.agents")
    environments = importlib.import_module("sweagent.environment.swe_env")
    repositories = importlib.import_module("sweagent.environment.repo")
    problems = importlib.import_module("sweagent.agent.problem_statement")
    litellm: Any = importlib.import_module("litellm")
    original_factory = litellm.utils.create_pretrained_tokenizer

    def local_tokenizer(identifier: str, **kwargs: Any) -> dict[str, Any]:
        if identifier == request["tokenizer_path"]:
            return litellm.utils.create_tokenizer(Path(identifier).read_text()) | {
                "identifier": identifier
            }
        return original_factory(identifier, **kwargs)

    litellm.utils.create_pretrained_tokenizer = local_tokenizer
    original = yaml.safe_load(Path(request["upstream_config"]).read_text())
    effective = copy.deepcopy(original)
    effective["agent"]["model"] = {
        "name": request["model_name"],
        "api_base": request["api_base"],
        "api_key": "EMPTY",
        "per_instance_cost_limit": 0.0,
        "total_cost_limit": 0.0,
        "max_input_tokens": 32768,
        "custom_tokenizer": {"identifier": request["tokenizer_path"]},
    }
    config = agents.DefaultAgentConfig(**effective["agent"])
    (output / "effective_config.json").write_text(config.model_dump_json(indent=2))
    deployment, link_dir = attach_rex(request)
    env = environments.SWEEnv(
        deployment=deployment,
        repo=repositories.PreExistingRepoConfig(repo_name="workspace", reset=False),
        post_startup_commands=[
            "export PIP_NO_INDEX=1 PIP_FIND_LINKS=/opt/native-tool-wheels",
        ],
    )
    agent = agents.DefaultAgent.from_config(config)
    problem = problems.TextProblemStatement(
        text=request["problem_statement"], id=request["instance_id"]
    )
    failure = None
    info: dict[str, Any] = {}
    try:
        env.start()
        result = agent.run(env=env, problem_statement=problem, output_dir=output)
        info = result.info
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        if getattr(agent, "traj_path", None) is not None:
            agent.save_trajectory()
        info = dict(getattr(agent, "info", {}))
    finally:
        env.close()
        shutil.rmtree(link_dir)
    native_trajectory = output / (request["instance_id"] + ".traj")
    if native_trajectory.exists():
        shutil.copyfile(native_trajectory, output / "trajectory.json")
    stats = agent.model.stats
    return {
        "patch": info.get("submission") or "",
        "error": failure or (None if info.get("submission") else info.get("exit_status")),
        "native_exit_status": info.get("exit_status"),
        "n_tool_calls": len(agent.trajectory),
        "n_model_calls": stats.api_calls,
        "input_tokens": stats.tokens_sent,
        "output_tokens": stats.tokens_received,
        "max_context_tokens": None,
        "token_usage_note": "Native SWE-agent token-counter estimates with the local Gemma tokenizer",
        "native_classes": {
            "agent": agents.DefaultAgent.__module__ + ".DefaultAgent",
            "environment": environments.SWEEnv.__module__ + ".SWEEnv",
            "tools": type(agent.tools).__module__ + "." + type(agent.tools).__name__,
            "runtime": "swerex.runtime.remote.RemoteRuntime + original server.LocalRuntime",
        },
        "prompt_sha256": {
            key: hashlib.sha256(value.encode()).hexdigest()
            for key, value in original["agent"]["templates"].items()
        },
    }
