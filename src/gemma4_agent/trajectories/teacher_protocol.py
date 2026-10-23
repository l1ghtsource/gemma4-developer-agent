import importlib.util
import os
from collections.abc import Mapping
from copy import deepcopy
from functools import cache
from pathlib import Path
from typing import Any, Literal

from gemma4_agent.trajectories.budgets import gemma_messages
from gemma4_agent.trajectories.contracts import CollectionConfig, digest

ReasoningEffort = Literal["low", "high", "max"]


@cache
def load_teacher_tokenizer(path: str | None) -> Any:
    if not path:
        raise ValueError("Complete teacher context counting requires a pinned local tokenizer")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer is None:
        raise ValueError("Teacher tokenizer could not be loaded")
    return tokenizer


def teacher_options(config: CollectionConfig, effort: ReasoningEffort) -> dict[str, Any]:
    """Declare model routing and thinking controls without a silent provider fallback."""
    if effort not in {"low", "high", "max"}:
        raise ValueError("Unregistered teacher reasoning effort")
    if config.teacher_protocol == "glm_vllm":
        if "deepseek" in config.model.lower():
            raise ValueError("DeepSeek requires an explicit DeepSeek protocol")
        return {"model": config.model, "chat_template_kwargs": {"reasoning_effort": effort}}
    if config.teacher_protocol == "deepseek_api":
        if not config.model.lower().startswith("deepseek"):
            raise ValueError("DeepSeek API requires an explicit DeepSeek model")
        return {
            "model": config.model,
            "thinking": {"type": "enabled"},
            "reasoning_effort": effort,
        }
    if config.teacher_protocol == "deepseek_vllm":
        if not config.model.lower().startswith("deepseek"):
            raise ValueError("DeepSeek vLLM requires an explicit DeepSeek model")
        return {
            "model": config.model,
            "chat_template_kwargs": {
                "thinking": True,
                "reasoning_effort": effort,
                "drop_thinking": False,
            },
        }
    # This profile is the discovered direct-API relay, not the different gateway
    # relay. Its model alias selects effort; no vLLM-only argument is sent.
    if config.model != "deepseek-flash":
        raise ValueError("DeepSeek relay requires the deepseek-flash model family")
    return {"model": "deepseek-flash-" + effort}


def require_teacher_options(
    config: CollectionConfig, request: dict[str, Any], effort: ReasoningEffort
) -> None:
    expected = teacher_options(config, effort)
    keys = {"model", "thinking", "reasoning_effort", "chat_template_kwargs"}
    if {key: request[key] for key in keys if key in request} != expected:
        raise ValueError("Actual teacher model or thinking controls changed")


def teacher_api_key(config: CollectionConfig) -> str | None:
    """Resolve credentials at execution only; config and journals contain no secret."""
    if config.teacher_api_key_env is None:
        if config.teacher_protocol == "deepseek_api":
            raise ValueError("DeepSeek API requires an explicit credential environment variable")
        return None
    value = os.environ.get(config.teacher_api_key_env)
    if not value or not value.strip():
        raise ValueError("Teacher credential environment variable is missing")
    if "\r" in value or "\n" in value:
        raise ValueError("Teacher credential contains an invalid header character")
    return value


def teacher_request_tokens(
    config: CollectionConfig, tokenizer: Any, request: dict[str, Any]
) -> int:
    """Count a complete local serialization; API server serialization is not authenticated."""
    options = {
        key: request[key]
        for key in ("model", "thinking", "reasoning_effort", "chat_template_kwargs")
        if key in request
    }
    efforts: list[ReasoningEffort] = ["low", "high", "max"]
    matches = [effort for effort in efforts if teacher_options(config, effort) == options]
    if len(matches) != 1:
        raise ValueError("Teacher request does not bind one registered reasoning effort")
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "reasoning_effort": matches[0],
    }
    if "tools" in request:
        kwargs["tools"] = deepcopy(request["tools"])
    if config.teacher_protocol != "glm_vllm":
        kwargs["thinking_mode"] = "thinking"
    if config.teacher_protocol == "deepseek_vllm":
        if not config.teacher_encoding_path or not config.teacher_encoding_sha256:
            raise ValueError("Local DeepSeek counting requires the pinned actual serving encoder")
        encoder = serving_encoder(config.teacher_encoding_path, config.teacher_encoding_sha256)
        conversation = deepcopy(request["messages"])
        if request.get("tools"):
            if not conversation or conversation[0]["role"] != "system":
                raise ValueError("DeepSeek tool counting requires its original system prefix")
            conversation[0]["tools"] = deepcopy(request["tools"])
        text = encoder.encode_messages(
            conversation,
            thinking_mode="thinking",
            reasoning_effort=matches[0],
            drop_thinking=False,
        )
        return len(tokenizer.encode(text, add_special_tokens=False))
    encoded = tokenizer.apply_chat_template(gemma_messages(request["messages"]), **kwargs)
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("Teacher counting returned more than one sequence")
        encoded = encoded[0]
    return len(encoded)


@cache
def serving_encoder(path: str, sha256: str) -> Any:
    """Load only an explicitly pinned pure tokenizer encoder, never a solver program."""
    source = Path(path)
    if digest(source) != sha256:
        raise ValueError("Actual DeepSeek serving encoder changed")
    spec = importlib.util.spec_from_file_location("pinned_deepseek_serving_encoder", source)
    if spec is None or spec.loader is None:
        raise ValueError("DeepSeek serving encoder is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
