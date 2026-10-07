from pathlib import Path

import pytest

from gemma4_agent.harnesses.native_openhands import openhands_llm_config, original_result


@pytest.mark.parametrize(
    ("patch", "error"),
    [("selected patch", None), ("native recovered patch", "native error"), ("", "native error")],
)
def test_original_aggregate_choice_and_error_patch_survive(patch: str, error: str | None) -> None:
    result = original_result(
        {"test_result": {"git_patch": patch}, "error": error},
        [
            {
                "test_result": {"git_patch": "different rejected patch"},
                "metrics": None,
                "history": None,
            }
        ],
    )
    assert result["patch"] == patch
    assert result["error"] == error
    assert result["input_tokens"] is None
    assert result["output_tokens"] is None


def test_cost_counts_all_critic_attempts_instead_of_selected_patch_only() -> None:
    attempts = [
        {
            "metrics": {
                "accumulated_token_usage": {"prompt_tokens": 10, "completion_tokens": 4},
                "token_usages": [{}, {}],
            },
            "history": [{"kind": "ActionEvent"}],
        },
        {
            "metrics": {
                "accumulated_token_usage": {"prompt_tokens": 30, "completion_tokens": 7},
                "token_usages": [{}],
            },
            "history": [{"kind": "MessageEvent"}, {"kind": "ActionEvent"}],
        },
    ]
    result = original_result({"test_result": {"git_patch": "selected"}}, attempts)
    assert result["input_tokens"] == 40
    assert result["output_tokens"] == 11
    assert result["n_model_calls"] == 3
    assert result["n_tool_calls"] == 2
    assert result["native_critic_attempts"] == 2


def test_model_connection_sets_context_without_extra_generation_or_task_limits() -> None:
    config = openhands_llm_config("openai/local-gemma", Path("/frozen/tokenizer.json"))
    assert config == {
        "model": "openai/local-gemma",
        "base_url": "http://127.0.0.1:39127/v1",
        "api_key": "EMPTY",
        "max_input_tokens": 32768,
        "custom_tokenizer": "/frozen/tokenizer.json",
    }
