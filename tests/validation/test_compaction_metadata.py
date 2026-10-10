import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from gemma4_agent.evaluation import runner


@pytest.mark.parametrize(
    ("budget", "shown", "enabled"),
    [
        (4096, True, True),
        (1024, True, True),
        (0, False, False),
        (4096, False, True),
        (0, True, False),
    ],
)
def test_compaction_descriptor_matches_inherited_thinking_without_output_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: int, shown: bool, enabled: bool
) -> None:
    class Summarizer:
        _DEFAULT_PROMPT_TEMPLATE = "Summarize {conversation_history}"

    module = ModuleType("google.adk.apps.llm_event_summarizer")
    monkeypatch.setattr(module, "LlmEventSummarizer", Summarizer, raising=False)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(runner, "MODEL", tmp_path)
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"temperature": 1, "top_p": 0.95, "top_k": 64})
    )
    policy = {
        "max_output_tokens": 4096,
        "thinking_config": {"thinking_budget": budget, "include_thoughts": shown},
    }
    descriptor = runner.official_compaction(policy)
    assert descriptor["sampling"]["thinking_token_budget"] == budget
    assert descriptor["sampling"]["enable_thinking"] is enabled
    assert descriptor["sampling"]["max_output_tokens"] is None
    assert descriptor["sampling"]["temperature"] is None
