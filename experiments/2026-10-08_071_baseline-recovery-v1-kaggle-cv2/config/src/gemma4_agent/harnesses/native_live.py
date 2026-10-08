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


def run_live(request: dict[str, Any], output: Path) -> dict[str, Any]:
    """Execute the original live-SWE configuration with a compatible native mini v1 backend."""
    sys.path.insert(0, str(Path(request["backend_source"]) / "src"))
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(output / "global-config")
    os.environ["MSWEA_SILENT_STARTUP"] = "1"
    agents = importlib.import_module("minisweagent.agents.default")
    models = importlib.import_module("minisweagent.models")
    environments = importlib.import_module("minisweagent.environments.docker")
    saving = importlib.import_module("minisweagent.run.utils.save")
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
    calls = []

    class AttachedDockerEnvironment(environments.DockerEnvironment):
        def __init__(self) -> None:
            self.logger = logging.getLogger("native_live.environment")
            self.container_id = request["container_id"]
            self.config = environments.DockerEnvironmentConfig(**environment_config)

        def execute(self, command: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(command)
            return super().execute(command, *args, **kwargs)

        def cleanup(self) -> None:
            pass

    model = models.get_model(config=effective["model"])
    context_stats = install_context_policy(
        model,
        request,
        output,
        prepare_messages=lambda messages: [
            {"role": message["role"], "content": message["content"]} for message in messages
        ],
    )
    agent = agents.DefaultAgent(model, AttachedDockerEnvironment(), **effective["agent"])
    (output / "effective_config.json").write_text(json.dumps(effective, indent=2))
    status, submission = "", ""
    failure = None
    try:
        status, submission = agent.run(request["problem_statement"])
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    finally:
        saving.save_traj(
            agent,
            output / "trajectory.json",
            exit_status=status,
            result=submission,
            instance_id=request["instance_id"],
            print_path=False,
        )
    usage = [
        message.get("extra", {}).get("response", {}).get("usage") for message in agent.messages
    ]
    usage = [item for item in usage if isinstance(item, dict)]
    return {
        "patch": submission if status == "Submitted" else "",
        "error": None if status == "Submitted" else failure or status,
        "native_exit_status": status,
        "context_policy_stats": context_stats,
        "n_tool_calls": len(calls),
        "n_model_calls": model.n_calls,
        "input_tokens": sum(item.get("prompt_tokens", 0) for item in usage) if usage else None,
        "output_tokens": sum(item.get("completion_tokens", 0) for item in usage) if usage else None,
        "max_context_tokens": max(item.get("total_tokens", 0) for item in usage) if usage else None,
        "native_classes": {
            "agent": agents.DefaultAgent.__module__ + ".DefaultAgent (v1.17.2)",
            "model": type(model).__module__ + "." + type(model).__name__,
            "environment_execute": environments.DockerEnvironment.__module__
            + ".DockerEnvironment.execute",
        },
        "prompt_sha256": {
            key: hashlib.sha256(config["agent"][key].encode()).hexdigest()
            for key in ("system_template", "instance_template", "action_observation_template")
        },
    }
