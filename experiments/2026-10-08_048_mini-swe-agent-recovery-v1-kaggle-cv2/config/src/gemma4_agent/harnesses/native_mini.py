import copy
import hashlib
import importlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from gemma4_agent.harnesses.native_context import install_context_policy


def run_mini(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Run the frozen upstream agent, model, parser and Docker command implementation."""
    source = Path(request["source"])
    sys.path.insert(0, str(source / "src"))
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(output / "global-config")
    os.environ["MSWEA_SILENT_STARTUP"] = "1"
    agents = importlib.import_module("minisweagent.agents.default")
    models = importlib.import_module("minisweagent.models")
    environments = importlib.import_module("minisweagent.environments.docker")
    config = yaml.safe_load(Path(request["upstream_config"]).read_text())
    effective = copy.deepcopy(config)
    effective["model"]["model_name"] = request["model_name"]
    effective["model"]["cost_tracking"] = "ignore_errors"
    effective["model"].setdefault("model_kwargs", {}).update(
        api_base=request["api_base"], api_key="EMPTY"
    )
    environment_config = dict(effective["environment"])
    environment_config.pop("environment_class", None)
    environment_config["image"] = request["image"]

    class AttachedDockerEnvironment(environments.DockerEnvironment):
        def __init__(self) -> None:
            self.logger = logging.getLogger("native_mini.environment")
            self.container_id = request["container_id"]
            self.config = environments.DockerEnvironmentConfig(**environment_config)

        def cleanup(self) -> None:
            pass  # The official evaluator owns this already prepared container.

    model = models.get_model(config=effective["model"])
    output.mkdir(parents=True, exist_ok=True)
    model_module = importlib.import_module("minisweagent.models.litellm_model")
    context_stats = install_context_policy(
        model,
        request,
        output,
        prepare_messages=model._prepare_messages_for_api,
        tools=[model_module.BASH_TOOL],
    )
    effective["model"]["model_kwargs"] = model.config.model_kwargs
    environment = AttachedDockerEnvironment()
    agent = agents.DefaultAgent(model, environment, **effective["agent"])
    (output / "effective_config.json").write_text(json.dumps(effective, indent=2))
    info: dict[str, Any] = {}
    failure = None
    try:
        info = agent.run(request["problem_statement"])
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        agent.save(output / "trajectory.json", {"info": info})
    submitted = info.get("exit_status") == "Submitted"
    usage = [
        message.get("extra", {}).get("response", {}).get("usage")
        for message in agent.messages
        if isinstance(message.get("extra", {}).get("response"), dict)
    ]
    usage = [item for item in usage if isinstance(item, dict)]
    return {
        "patch": str(info.get("submission") or ""),
        "error": None
        if submitted
        else failure or str(info.get("exit_status") or "No native submission"),
        "native_exit_status": info.get("exit_status"),
        "context_policy_stats": context_stats,
        "n_tool_calls": sum(
            len(message.get("extra", {}).get("actions", [])) for message in agent.messages
        ),
        "n_model_calls": agent.n_calls,
        "input_tokens": sum(item.get("prompt_tokens", 0) for item in usage) if usage else None,
        "output_tokens": sum(item.get("completion_tokens", 0) for item in usage) if usage else None,
        "max_context_tokens": max(item.get("total_tokens", 0) for item in usage) if usage else None,
        "cost_usd": None,
        "cost_note": "Local Gemma has no provider dollar price; native cost tracking ignores missing prices",
        "native_classes": {
            "agent": agents.DefaultAgent.__module__ + ".DefaultAgent",
            "model": type(model).__module__ + "." + type(model).__name__,
            "environment_execute": environments.DockerEnvironment.__module__
            + ".DockerEnvironment.execute",
        },
        "prompt_sha256": {
            key: hashlib.sha256(config["agent"][key].encode()).hexdigest()
            for key in ("system_template", "instance_template")
        },
    }
