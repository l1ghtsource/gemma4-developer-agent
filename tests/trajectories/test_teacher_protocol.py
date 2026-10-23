import asyncio
import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.guided_diagnostics import require_guided_diagnostic_settings
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_generation_lineage,
    normalize_response,
    public_generation_request,
    public_prefix,
)
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture
from gemma4_agent.trajectories.teacher_endpoint import (
    deepseek_collection_config,
    inspect_teacher_endpoint,
)
from gemma4_agent.trajectories.teacher_protocol import (
    require_teacher_options,
    teacher_api_key,
    teacher_options,
    teacher_request_tokens,
)


@pytest.fixture
def config() -> CollectionConfig:
    return deepseek_collection_config(
        endpoint="http://127.0.0.1:18780/v1",
        protocol="deepseek_relay",
        api_key_env=None,
        gemma_tokenizer="local-gemma",
        teacher_tokenizer="local-deepseek",
        docker_host="unused",
    )


@pytest.mark.parametrize("effort", ["low", "high", "max"])
@pytest.mark.parametrize(
    "protocol", ["glm_vllm", "deepseek_api", "deepseek_relay", "deepseek_vllm"]
)
def test_effort_and_model_are_explicit_per_provider(
    config: CollectionConfig, effort: Any, protocol: Any
) -> None:
    config = config.model_copy(
        update={
            "teacher_protocol": protocol,
            "model": "glm-5-3-flash" if protocol == "glm_vllm" else "deepseek-flash",
        }
    )
    options = teacher_options(config, effort)
    require_teacher_options(config, options, effort)
    if protocol == "glm_vllm":
        assert options == {
            "model": "glm-5-3-flash",
            "chat_template_kwargs": {"reasoning_effort": effort},
        }
    elif protocol == "deepseek_api":
        assert options == {
            "model": "deepseek-flash",
            "thinking": {"type": "enabled"},
            "reasoning_effort": effort,
        }
    elif protocol == "deepseek_relay":
        assert options == {"model": "deepseek-flash-" + effort}
    else:
        assert options == {
            "model": "deepseek-flash",
            "chat_template_kwargs": {
                "thinking": True,
                "reasoning_effort": effort,
                "drop_thinking": False,
            },
        }
    with pytest.raises(ValueError, match="controls changed"):
        require_teacher_options(config, options | {"model": "wrong-model"}, effort)


def test_deepseek_cannot_silently_take_glm_controls(config: CollectionConfig) -> None:
    with pytest.raises(ValueError, match="explicit DeepSeek protocol"):
        teacher_options(config.model_copy(update={"teacher_protocol": "glm_vllm"}), "low")
    with pytest.raises(ValueError, match="model family"):
        teacher_options(config.model_copy(update={"model": "deepseek-gw-low"}), "low")


@pytest.mark.parametrize("final", [False, True])
def test_actual_deepseek_request_keeps_all_native_reasoning_and_disallows_final_action(
    config: CollectionConfig, final: bool
) -> None:
    messages = [
        {"role": "system", "content": "public policy"},
        {"role": "user", "content": "public issue"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Original λ reasoning\r\n",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"filepath":"api.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "Actual source"},
    ]
    before = deepcopy(messages)
    tools = [
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
    ]
    request = public_generation_request(config, NaturalSettings(), messages, tools, final=final)
    assert request["messages"] == before
    assert messages == before
    assert request["model"] == "deepseek-flash-high"
    assert request["tools"] == tools
    assert request["tool_choice"] == ("none" if final else "auto")
    assert "chat_template_kwargs" not in request


@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize(("temperature", "top_p"), [(0.2, None), (1.0, 0.95), (1.0, 1.0)])
def test_actor_sampling_is_explicit_and_preserves_the_original_context(
    config: CollectionConfig, final: bool, temperature: float, top_p: float | None
) -> None:
    messages = [{"role": "system", "content": "Policy"}, {"role": "user", "content": "Issue"}]
    original_config = config.model_dump()
    settings = NaturalSettings(actor_temperature=temperature, actor_top_p=top_p)
    request = public_generation_request(config, settings, messages, [], final=final)
    assert request["temperature"] == temperature
    assert request.get("top_p") == top_p
    assert ("top_p" in request) == (top_p is not None)
    assert request["messages"] == messages
    assert config.model_dump() == original_config


@pytest.mark.parametrize("changed", [{"temperature": 0.2}, {"top_p": 1.0}])
def test_generation_auditor_refuses_unregistered_actor_sampling(
    config: CollectionConfig, tmp_path: Path, changed: dict[str, float]
) -> None:
    task = {"repo": "owner/project", "base_commit": "a" * 40, "problem_statement": "Issue"}
    prefix = public_prefix(task, "Policy")
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    settings = NaturalSettings(actor_temperature=1.0, actor_top_p=0.95)
    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Read the actual source before choosing an edit.",
        "tool_calls": [
            {
                "id": "fresh",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"filepath": "api.py"}'},
            }
        ],
    }
    request = public_generation_request(config, settings, prefix, tools, final=False)
    request.update(changed)
    with gzip.open(tmp_path / "provider.jsonl.gz", "wt") as stream:
        stream.write(
            json.dumps(
                {
                    "request": request,
                    "response": {
                        "choices": [{"finish_reason": "tool_calls", "message": assistant}]
                    },
                }
            )
            + "\n"
        )
    with pytest.raises(ValueError, match="registered profile"):
        check_generation_lineage(
            tmp_path, [*prefix, assistant], tools, "Policy", task, settings, config=config
        )


def test_token_count_uses_complete_copy_and_deepseek_template(config: CollectionConfig) -> None:
    seen = []

    class Tokenizer:
        def apply_chat_template(self, messages: Any, **kwargs: Any) -> Any:
            seen.append((messages, kwargs))
            return {"input_ids": [1, 2, 3]}

    request = {
        **teacher_options(config, "low"),
        "messages": [
            {
                "role": "assistant",
                "reasoning_content": "original",
                "tool_calls": [{"function": {"arguments": '{"path":"api.py"}'}}],
            }
        ],
        "tools": [{"function": {"name": "read_file"}}],
    }
    before = deepcopy(request)
    assert teacher_request_tokens(config, Tokenizer(), request) == 3
    assert request == before
    assert seen[0][0][0]["tool_calls"][0]["function"]["arguments"] == {"path": "api.py"}
    assert seen[0][0][0]["reasoning_content"] == "original"
    assert seen[0][1]["thinking_mode"] == "thinking"
    assert seen[0][1]["reasoning_effort"] == "low"
    with pytest.raises(ValueError, match="one registered"):
        teacher_request_tokens(config, Tokenizer(), request | {"thinking": {"type": "disabled"}})


def test_conflicting_native_reasoning_is_never_selected_or_rewritten() -> None:
    raw = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": "done", "reasoning": "a", "reasoning_content": "b"},
            }
        ]
    }
    with pytest.raises(ValueError, match="Conflicting"):
        normalize_response(raw, set(), final=True, minimum_reasoning=0)


def test_no_json_or_final_prose_substitutes_for_missing_native_reasoning() -> None:
    raw = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": '"reasoning": "made up"',
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
            }
        ]
    }
    with pytest.raises(ValueError, match="substantive original reasoning"):
        normalize_response(raw, {"read_file"}, final=False, minimum_reasoning=1)


def test_credentials_require_explicit_environment_and_never_enter_journal(
    config: CollectionConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = config.model_copy(
        update={"teacher_protocol": "deepseek_api", "teacher_api_key_env": "TEACHER_TEST_KEY"}
    )
    monkeypatch.delenv("TEACHER_TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="missing"):
        teacher_api_key(config)
    monkeypatch.setenv("TEACHER_TEST_KEY", "sensitive-test-credential")
    capture = ProviderCapture(tmp_path)

    async def answer(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sensitive-test-credential"
        return httpx.Response(
            200, json={"usage": {"prompt_tokens": 2, "completion_tokens": 1}}, request=request
        )

    async def run() -> None:
        async with CapturedClient(
            capture,
            transport=httpx.MockTransport(answer),
            headers={"Authorization": "Bearer " + (teacher_api_key(config) or "")},
        ) as client:
            await client.post(config.endpoint + "/chat/completions", json={"messages": []})

    asyncio.run(run())
    assert "sensitive-test-credential" not in config.model_dump_json()
    for path in tmp_path.glob("*.gz"):
        with gzip.open(path, "rt") as stream:
            assert "sensitive-test-credential" not in stream.read()
    assert capture.summary()["usage_complete"]


@pytest.mark.parametrize("mode", ["ready", "missing", "closed"])
def test_endpoint_discovery_is_not_model_or_reasoning_proof(
    config: CollectionConfig, mode: str
) -> None:
    async def answer(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        if mode == "closed":
            raise httpx.ConnectError("closed", request=request)
        return httpx.Response(
            200,
            json={
                "data": [{"id": "deepseek-flash-low"}, {"id": "deepseek-flash-high"}]
                if mode == "ready"
                else [{"id": "glm-5-3-flash"}]
            },
        )

    report = asyncio.run(inspect_teacher_endpoint(config, transport=httpx.MockTransport(answer)))
    assert report["passed"] == (mode == "ready")
    assert report["model_calls"] == 0
    assert not report["reasoning_round_trip_proven"]
    assert not report["training_qualified"]


def test_blind_native_method_is_explicit_and_keeps_original_limits() -> None:
    settings = NaturalSettings(
        teaching_mode="unassisted", public_attempts=2, attempt_seconds=1800, response_tokens=4096
    )
    require_guided_diagnostic_settings(settings, blind_native=True)
    with pytest.raises(ValueError, match="Raw guided"):
        require_guided_diagnostic_settings(settings)
    with pytest.raises(ValueError, match="Raw guided"):
        require_guided_diagnostic_settings(
            settings.model_copy(update={"response_candidates": 2}), blind_native=True
        )
