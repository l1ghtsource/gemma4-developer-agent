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

from gemma4_agent.harnesses.native_gemma import GemmaReasoningBridge
from gemma4_agent.harnesses.native_swe_context import (
    install_completion_audit,
    install_swe_context_policy,
)
from gemma4_agent.harnesses.native_swe_environment import (
    audit_swe_environment,
    install_swe_environment,
)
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
        "import sys; sys.path.insert(0,'/opt/native-rex'); "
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
            "exec python -I -S -c " + shlex.quote(server_code) + " > /tmp/rex.log 2>&1",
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
    reasoning_bridge = GemmaReasoningBridge() if request.get("gemma_reasoning_bridge") else None
    provider_usage = install_completion_audit(litellm, output, bridge=reasoning_bridge)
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
    agent = agents.DefaultAgent.from_config(config)
    context_stats = install_swe_context_policy(
        agent.model,
        request,
        output,
        prepare_messages=reasoning_bridge.prepare_messages if reasoning_bridge else None,
    )
    effective_config = config.model_dump(mode="json")
    effective_config["model"] = agent.model.config.model_dump(mode="json")
    (output / "effective_config.json").write_text(json.dumps(effective_config, indent=2) + "\n")
    problem = problems.TextProblemStatement(
        text=request["problem_statement"], id=request["instance_id"]
    )
    deployment, link_dir = attach_rex(request)
    env = environments.SWEEnv(
        deployment=deployment,
        repo=repositories.PreExistingRepoConfig(repo_name="workspace", reset=False),
        post_startup_commands=[
            "export PIP_NO_INDEX=1 PIP_FIND_LINKS=/opt/native-tool-wheels",
        ],
    )
    failure = None
    info: dict[str, Any] = {}
    environment_adapter: dict[str, Any] = {}
    try:
        env.start()
        if request.get("swe_environment_policy") is not None:
            environment_adapter = install_swe_environment(
                env, request, output, [bundle.path for bundle in config.tools.bundles]
            )
            hooks = importlib.import_module("sweagent.agent.hooks.abstract")

            class EnvironmentAudit(hooks.AbstractAgentHook):
                def on_setup_attempt(self) -> None:
                    audit_swe_environment(env, output)

            agent.add_hook(EnvironmentAudit())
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
        "environment_adapter": environment_adapter,
        "context_policy_stats": context_stats,
        "gemma_reasoning_bridge_stats": reasoning_bridge.stats if reasoning_bridge else {},
        "n_tool_calls": len(agent.trajectory),
        "n_model_calls": provider_usage["requests"],
        "input_tokens": provider_usage["input_tokens"]
        if provider_usage["responses_with_usage"]
        else None,
        "output_tokens": provider_usage["output_tokens"]
        if provider_usage["responses_with_usage"]
        else None,
        "max_context_tokens": provider_usage["max_context_tokens"]
        if provider_usage["responses_with_usage"]
        else None,
        "provider_usage": provider_usage,
        "native_token_estimates": {
            "input_tokens": stats.tokens_sent,
            "output_tokens": stats.tokens_received,
            "api_calls": stats.api_calls,
        },
        "token_usage_note": "Actual completion response usage includes tool arguments and thinking; failed requests without a usage response have unknown token cost. Native estimates are retained separately.",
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
