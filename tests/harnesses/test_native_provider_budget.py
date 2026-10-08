import hashlib
import json
from pathlib import Path

import httpx
import pytest

from gemma4_agent.harnesses.native_provider_budget import (
    PROVIDER_BUDGET_POLICY,
    ProviderBudgetBridge,
    fit_provider_output,
    fit_provider_window,
    verify_provider_budget_audit,
)


@pytest.fixture
def native_request() -> dict:
    return {
        "model": "gemma",
        "messages": [
            {"role": "system", "content": "Original policy"},
            {"role": "user", "content": "Original issue"},
        ],
        "tools": [{"type": "function", "function": {"name": "original_tool"}}],
        "temperature": 0.8,
        "top_p": 0.9,
        "stream": True,
        "max_tokens": 16384,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_window_preserves_multiple_system_messages_issue_tools_and_tool_pairing() -> None:
    issue = "Original full issue with whitespace\n  intact"
    messages = [
        {"role": "system", "content": "Identity"},
        {"role": "system", "content": "Original tool policy"},
        {"role": "user", "content": issue},
    ]
    for index in range(24):
        messages.extend(
            [
                {"role": "assistant", "content": "Action", "tool_calls": [{"id": str(index)}]},
                {"role": "tool", "tool_call_id": str(index), "content": "output\n" * 10000},
            ]
        )
    request = {"messages": messages, "tools": [{"name": "native"}], "temperature": 0.8}
    before = json.loads(json.dumps(request))
    view, event = fit_provider_window(
        request, lambda item: sum(len(str(m)) for m in item["messages"])
    )
    assert view["messages"][:3] == messages[:3]
    assert view["tools"] == request["tools"]
    assert view["temperature"] == 0.8
    assert request == before
    assert event["prompt_tokens"] <= 32768 - 8192 - 128
    assert event["removed_action_groups"] >= 1
    calls = {call["id"] for m in view["messages"] for call in m.get("tool_calls", [])}
    results = {m["tool_call_id"] for m in view["messages"] if m["role"] == "tool"}
    assert calls == results
    assert "23" in calls


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_output_only_adaptation_preserves_native_policy(native_request: dict, field: str) -> None:
    native_request[field] = native_request.pop("max_tokens")
    before = json.loads(json.dumps(native_request))
    forwarded, event = fit_provider_output(native_request, 21241, PROVIDER_BUDGET_POLICY)
    assert forwarded[field] == 11399
    assert {key: value for key, value in forwarded.items() if key != field} == {
        key: value for key, value in before.items() if key != field
    }
    assert native_request == before
    assert event["reserved_context_tokens"] == 32768


@pytest.mark.parametrize("count", [32640, 32768, 40000])
def test_oversized_inputs_are_rejected_without_truncation(native_request: dict, count: int) -> None:
    before = json.loads(json.dumps(native_request))
    with pytest.raises(ValueError, match="Native prompt"):
        fit_provider_output(native_request, count, PROVIDER_BUDGET_POLICY)
    assert native_request == before


@pytest.mark.parametrize("count", [None, True, -1, 0])
def test_invalid_tokenizer_counts_fail_closed(native_request: dict, count: int) -> None:
    with pytest.raises(ValueError, match="tokenizer"):
        fit_provider_output(native_request, count, PROVIDER_BUDGET_POLICY)


def test_missing_output_limit_is_bounded_explicitly(native_request: dict) -> None:
    native_request.pop("max_tokens")
    forwarded, event = fit_provider_output(native_request, 10000, PROVIDER_BUDGET_POLICY)
    assert forwarded["max_tokens"] == 22640
    assert event["native_output_tokens"] is None
    assert event["changed"]


@pytest.mark.parametrize("value", [0, -1, True, "4000"])
def test_invalid_native_output_allowance_is_rejected(native_request: dict, value: object) -> None:
    native_request["max_tokens"] = value
    with pytest.raises(ValueError, match="allowance"):
        fit_provider_output(native_request, 10000, PROVIDER_BUDGET_POLICY)


def test_ambiguous_output_allowances_are_rejected(native_request: dict) -> None:
    native_request["max_completion_tokens"] = 4000
    with pytest.raises(ValueError, match="ambiguous"):
        fit_provider_output(native_request, 10000, PROVIDER_BUDGET_POLICY)


@pytest.mark.parametrize("count", [10000, 21241, 32768])
def test_http_bridge_preserves_stream_and_audits_actual_requests(
    tmp_path: Path, native_request: dict, count: int
) -> None:
    observed: list[dict] = []
    raw_observed: list[bytes] = []
    stream = b'data: {"choices":[{"delta":{"content":"original response"}}]}\n\n'
    stream += b"data: [DONE]\n\n" + b" " * 200_000

    def provider(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path == "/tokenize":
            assert payload["messages"] == native_request["messages"]
            assert payload["tools"] == native_request["tools"]
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
            assert payload["add_generation_prompt"] is True
            return httpx.Response(200, json={"count": count})
        assert request.url.path == "/v1/chat/completions"
        observed.append(payload)
        raw_observed.append(request.content)
        return httpx.Response(
            200, stream=httpx.ByteStream(stream), headers={"Content-Type": "text/event-stream"}
        )

    bridge = ProviderBudgetBridge("http://127.0.0.1:9999/v1", tmp_path, PROVIDER_BUDGET_POLICY)
    bridge._client.close()
    bridge._client = httpx.Client(transport=httpx.MockTransport(provider))
    bridge.start()
    raw = json.dumps(native_request, indent=2).encode()
    try:
        with httpx.Client(trust_env=False) as client:
            response = client.post(
                f"http://{bridge.address[0]}:{bridge.address[1]}/v1/chat/completions",
                content=raw,
            )
        if count >= 32640:
            assert response.status_code == 400
            assert response.json()["error"]["code"] == "context_length_exceeded"
            assert not observed
            assert bridge.stats()["rejected_queries"] == 1
            assert bridge.stats()["max_native_prompt_tokens"] == count
        else:
            assert response.status_code == 200
            assert response.content == stream
            captures = list((tmp_path / "provider-responses").glob("*.bin"))
            assert len(captures) == 1
            assert captures[0].read_bytes() == stream
            metadata = json.loads(captures[0].with_suffix(".json").read_text())
            assert metadata["body_sha256"] == hashlib.sha256(stream).hexdigest()
            assert metadata["complete"] is True
            assert metadata["status_code"] == 200
            assert (
                observed[0] == fit_provider_output(native_request, count, PROVIDER_BUDGET_POLICY)[0]
            )
            if count == 10000:
                assert raw_observed == [raw]
            verify_provider_budget_audit(tmp_path, observed)
            with pytest.raises(ValueError, match="actual model HTTP"):
                verify_provider_budget_audit(tmp_path, [observed[0] | {"temperature": 0}])
            with pytest.raises(ValueError, match="actual model HTTP"):
                verify_provider_budget_audit(tmp_path, [*observed, *observed])
        recorded = json.loads((tmp_path / "provider_requests.jsonl").read_text())
        assert recorded["request"] == native_request
    finally:
        bridge.stop()


def test_provider_tokenizer_failure_does_not_send_inference(
    tmp_path: Path, native_request: dict
) -> None:
    requests: list[str] = []

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        return httpx.Response(503, json={"error": "Tokenizer unavailable"})

    bridge = ProviderBudgetBridge("http://127.0.0.1:9999/v1", tmp_path, PROVIDER_BUDGET_POLICY)
    bridge._client.close()
    bridge._client = httpx.Client(transport=httpx.MockTransport(provider))
    try:
        with pytest.raises(ValueError, match="token budget failed"):
            bridge.prepare(json.dumps(native_request).encode())
        assert requests == ["/tokenize"]
        assert bridge.stats()["rejected_queries"] == 1
    finally:
        bridge.stop()
