from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from gemma4_agent.trajectories.contracts import CollectionConfig, write_json
from gemma4_agent.trajectories.teacher_protocol import teacher_api_key, teacher_options


def deepseek_collection_config(
    *,
    endpoint: str,
    gemma_tokenizer: str,
    teacher_tokenizer: str,
    docker_host: str,
    protocol: str = "deepseek_api",
    api_key_env: str | None = "DEEPSEEK_API_KEY",
) -> CollectionConfig:
    """Create a new bounded profile; never edit a historical collection config."""
    return CollectionConfig.model_validate(
        {
            "teacher_protocol": protocol,
            "model": "deepseek-flash",
            "endpoint": endpoint.rstrip("/"),
            "teacher_api_key_env": api_key_env,
            "gemma_tokenizer": gemma_tokenizer,
            "teacher_tokenizer": teacher_tokenizer,
            "docker_host": docker_host,
            "seed": "deepseek-native-dev6-v1",
            "tasks": 6,
            "workers": 2,
            "teacher_attempts": 2,
            "teacher_compaction": False,
            "teacher_turns": 60,
            "teacher_tool_calls": 60,
            "teacher_command_seconds": 60,
            "student": {"tool_calls": 60},
        }
    )


async def inspect_teacher_endpoint(
    config: CollectionConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Read model discovery only; this neither generates tokens nor authenticates weights."""
    address = urlsplit(config.endpoint)
    if (
        address.scheme not in {"http", "https"}
        or not address.hostname
        or address.username
        or address.password
        or address.query
        or address.fragment
    ):
        raise ValueError("Teacher endpoint must be a credential-free HTTP base URL")
    report: dict[str, Any] = {
        "schema": "teacher_endpoint_discovery_v1",
        "at_utc": datetime.now(UTC).isoformat(),
        "endpoint": config.endpoint,
        "protocol": config.teacher_protocol,
        "routes": {effort: teacher_options(config, effort) for effort in ["low", "high", "max"]},
        "model_calls": 0,
        "native_calls": 0,
        "model_weights_authenticated": False,
        "reasoning_round_trip_proven": False,
        "training_qualified": False,
        "passed": False,
    }
    try:
        key = teacher_api_key(config)
        async with httpx.AsyncClient(
            timeout=10,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
            headers={"Authorization": "Bearer " + key} if key else {},
        ) as client:
            response = await client.get(config.endpoint + "/models")
            report["http_status"] = response.status_code
            response.raise_for_status()
            payload = response.json()
            models = [row["id"] for row in payload["data"] if isinstance(row.get("id"), str)]
            report["advertised_models"] = models
            # The initial actor uses high and the reviewers low. Max is optional
            # and may not be selected until its own route is verified.
            required = {teacher_options(config, effort)["model"] for effort in ["low", "high"]}
            report["missing_required_routes"] = sorted(required - set(models))
            report["passed"] = required <= set(models)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        # Exception strings can contain upstream URLs or credential echoes.
        report["error_type"] = type(exc).__name__
    return report


async def save_endpoint_inspection(config: CollectionConfig, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config.model_dump())
    report = await inspect_teacher_endpoint(config)
    write_json(output / "result.json", report)
    return report
