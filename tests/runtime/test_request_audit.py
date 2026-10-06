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


def test_http_audit_accepts_official_sampling_with_explicit_seed(official_payload: dict) -> None:
    validate_sampling(official_payload, 0)
