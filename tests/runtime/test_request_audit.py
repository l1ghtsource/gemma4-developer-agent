import pytest

from scripts.runtime.request_audit import validate_sampling


@pytest.fixture
def official_payload() -> dict:
    return {
        "seed": 0,
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": 16384,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": 4096,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 1),
        ("temperature", 0),
        ("top_p", 1),
        ("max_tokens", 4096),
        ("thinking_token_budget", 0),
        ("chat_template_kwargs", {"enable_thinking": False}),
    ],
)
def test_http_audit_rejects_silently_dropped_or_changed_settings(
    official_payload: dict,
    key: str,
    value: object,
) -> None:
    official_payload[key] = value
    with pytest.raises(ValueError, match="HTTP"):
        validate_sampling(official_payload, 0)


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_http_audit_accepts_official_sampling_with_explicit_seed(
    official_payload: dict, field: str
) -> None:
    official_payload[field] = official_payload.pop("max_tokens")
    validate_sampling(official_payload, 0)


def test_unchanged_sample_accepts_absent_seed_and_rejects_seed_injection(
    official_payload: dict,
) -> None:
    del official_payload["seed"]
    assert validate_sampling(official_payload, None) == "agent"
    official_payload["seed"] = 0
    with pytest.raises(ValueError, match="HTTP seed"):
        validate_sampling(official_payload, None)


@pytest.mark.parametrize("actual_limit", [8192, 16384])
def test_candidate_output_limit_is_checked_against_its_own_yaml(
    official_payload: dict, actual_limit: int
) -> None:
    official_payload["max_tokens"] = actual_limit
    policy = {
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 40,
        "max_output_tokens": 8192,
        "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
    }
    if actual_limit == 8192:
        assert validate_sampling(official_payload, 0, sampling=policy) == "agent"
    else:
        with pytest.raises(ValueError, match="max output"):
            validate_sampling(official_payload, 0, sampling=policy)


@pytest.mark.parametrize("top_k", [None, 40.0, 64.0])
def test_compaction_keeps_standard_omissions_and_inherited_candidate_top_k(
    compaction_payload: dict,
    top_k: float | None,
) -> None:
    policy = {
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 40,
        "max_output_tokens": 8192,
        "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
    }
    compaction_payload["top_k"] = top_k
    if top_k == 64:
        with pytest.raises(ValueError, match="compaction top_k"):
            validate_sampling(
                compaction_payload, 0, compaction_prefix="Pinned summary: ", sampling=policy
            )
    else:
        assert (
            validate_sampling(
                compaction_payload, 0, compaction_prefix="Pinned summary: ", sampling=policy
            )
            == "official_compaction"
        )


@pytest.mark.parametrize("legacy_value", [4096, 32768])
def test_audit_uses_completion_limit_precedence_from_pinned_vllm(
    official_payload: dict, legacy_value: int
) -> None:
    official_payload["max_tokens"] = legacy_value
    official_payload["max_completion_tokens"] = 16384
    validate_sampling(official_payload, 0)
    official_payload["max_completion_tokens"] = 8192
    with pytest.raises(ValueError, match="max output"):
        validate_sampling(official_payload, 0)


@pytest.fixture
def compaction_payload(official_payload: dict) -> dict:
    for key in ("temperature", "top_p", "max_tokens"):
        del official_payload[key]
    official_payload["messages"] = [{"role": "user", "content": "Pinned summary: history"}]
    return official_payload


@pytest.mark.parametrize("seed", [0, 1])
def test_native_compaction_preserves_adk_omissions_and_seed(
    compaction_payload: dict, seed: int
) -> None:
    compaction_payload["seed"] = seed
    assert (
        validate_sampling(compaction_payload, seed, compaction_prefix="Pinned summary: ")
        == "official_compaction"
    )


def test_unseeded_native_compaction_preserves_unspecified_seed(
    compaction_payload: dict,
) -> None:
    del compaction_payload["seed"]
    assert (
        validate_sampling(compaction_payload, None, compaction_prefix="Pinned summary: ")
        == "official_compaction"
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 1),
        ("thinking_token_budget", 0),
        ("temperature", 0.2),
        ("top_p", 0.95),
        ("max_completion_tokens", 16384),
        ("tools", [{"function": {"name": "run_command"}}]),
        ("messages", [{"role": "user", "content": "An ordinary agent request"}]),
        ("messages", [{"role": "system", "content": "Pinned summary: history"}]),
    ],
)
def test_compaction_exception_cannot_bypass_agent_or_changed_default_checks(
    compaction_payload: dict, key: str, value: object
) -> None:
    compaction_payload[key] = value
    with pytest.raises(ValueError, match="HTTP"):
        validate_sampling(compaction_payload, 0, compaction_prefix="Pinned summary: ")
