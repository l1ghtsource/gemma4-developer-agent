from typing import Any


def validate_sampling(
    payload: dict[str, Any],
    seed: int | None,
    *,
    compaction_prefix: str | None = None,
    sampling: dict[str, Any] | None = None,
) -> str:
    """Check effective HTTP values against a candidate without changing the request."""
    if payload.get("seed") != seed:
        raise ValueError(f"Effective HTTP seed differs: {payload.get('seed')!r} != {seed!r}")
    policy = (
        sampling
        if sampling is not None
        else {
            "temperature": 0.2,
            "top_p": 0.95,
            "max_output_tokens": 16384,
            "thinking_config": {"include_thoughts": True, "thinking_budget": 4096},
        }
    )
    messages = payload.get("messages", [])
    compaction = bool(
        compaction_prefix
        and not payload.get("tools")
        and len(messages) == 1
        and messages[0].get("role") == "user"
        and isinstance(messages[0].get("content"), str)
        and messages[0]["content"].startswith(compaction_prefix)
    )
    # ADK's summarizer reuses the compiled model route, including its thinking settings.
    # Its generation config omits temperature and output limits, but not route extras.
    thinking = policy["thinking_config"]
    if (
        payload.get("chat_template_kwargs", {}).get("enable_thinking")
        != thinking["include_thoughts"]
    ):
        raise ValueError("Effective HTTP thinking mode differs")
    expected_budget = thinking["thinking_budget"]
    actual_budget = payload.get("thinking_token_budget")
    disabled_zero = (
        thinking["include_thoughts"] is False
        and expected_budget == 0
        and actual_budget in (None, 0)
    )
    if not disabled_zero and actual_budget != expected_budget:
        raise ValueError("Effective HTTP thinking budget differs")
    if compaction:
        for key in ("temperature", "top_p", "max_tokens", "max_completion_tokens"):
            if payload.get(key) is not None:
                raise ValueError(f"Effective HTTP compaction {key} differs from ADK default")
        if payload.get("top_k") not in (None, policy.get("top_k")):
            raise ValueError(
                "Effective HTTP compaction top_k differs from the candidate model route"
            )
        return "official_compaction"
    for key in ("temperature", "top_p"):
        if key in policy and payload.get(key) != policy[key]:
            raise ValueError(
                f"Effective HTTP {key} differs: {payload.get(key)!r} != {policy[key]!r}"
            )
    # Some pinned SDK routes omit top_k. Record that omission rather than inject it.
    if (
        "top_k" in policy
        and payload.get("top_k") is not None
        and payload["top_k"] != policy["top_k"]
    ):
        raise ValueError("Effective HTTP top_k differs")
    maximum = payload.get("max_completion_tokens")
    if maximum is None:
        maximum = payload.get("max_tokens")
    if "max_output_tokens" in policy and maximum != policy["max_output_tokens"]:
        raise ValueError(
            f"Effective HTTP max output tokens differs: {maximum!r} != {policy['max_output_tokens']!r}"
        )
    return "agent"
