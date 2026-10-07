import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.harnesses.native_agentless_context import (
    AGENTLESS_CONTEXT_POLICY,
    AgentlessContext,
    compact_localization_literals,
    compact_skeleton_source,
)


@pytest.fixture
def context(tmp_path: Path) -> AgentlessContext:
    def config(message: Any, max_tokens: int, model: str) -> dict[str, Any]:
        messages = message if isinstance(message, list) else [{"role": "user", "content": message}]
        return {
            "model": model,
            "messages": [{"role": "system", "content": "You are a helpful assistant."}, *messages],
            "max_tokens": max_tokens,
        }

    adapter = AgentlessContext(
        {
            "agentless_context_policy": AGENTLESS_CONTEXT_POLICY,
            "model_name": "openai/gemma",
            "api_base": "http://localhost:8211/v1",
        },
        tmp_path,
        SimpleNamespace(create_chatgpt_config=config),
    )

    def tokenize(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert str(request.url) == "http://localhost:8211/tokenize"
        assert payload["model"] == "gemma"
        assert payload["messages"][0]["role"] == "system"
        assert payload["add_generation_prompt"] is True
        return httpx.Response(
            200, json={"count": 30 + sum(len(m["content"]) // 3 for m in payload["messages"])}
        )

    adapter.client.close()
    adapter.client = httpx.Client(transport=httpx.MockTransport(tokenize))
    return adapter


@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("agentless.repair.repair", 4096),
        ("agentless.test.generate_reproduction_tests", 2048),
        ("agentless.fl.localize", 1024),
        ("agentless.test.select_regression_tests", 1024),
    ],
)
def test_native_requests_keep_sampling_issue_and_sample_count(
    context: AgentlessContext, stage: str, expected: int
) -> None:
    original = {
        "model": "gemma",
        "messages": [
            {"role": "system", "content": "Original system"},
            {"role": "user", "content": "Original issue and code"},
        ],
        "max_tokens": 1024,
        "temperature": 0.8,
        "n": 9,
    }
    prepared = context.prepare(original, stage)
    assert prepared == original | {"max_tokens": expected}
    assert original["max_tokens"] == 1024
    assert context.stats["max_reserved_context_tokens"] <= 32768
    event = json.loads((context.output / "context_events.jsonl").read_text())
    assert event["samples"] == 9
    assert event["output_tokens"] == expected


def test_oversized_issue_or_editable_repair_context_is_rejected_without_truncation(
    context: AgentlessContext,
) -> None:
    message = [{"role": "system", "content": "original"}, {"role": "user", "content": "x" * 100000}]
    with pytest.raises(ValueError, match="refusing to truncate"):
        context.prepare({"messages": message, "max_tokens": 1024}, "agentless.repair.repair")
    assert len(message[1]["content"]) == 100000
    assert context.stats["queries"] == 0


def test_token_counter_uses_full_native_chat_and_caches_identical_views(
    context: AgentlessContext,
) -> None:
    value = context.count("original problem")
    assert value > len("original problem") // 3
    assert context.count("original problem") == value
    assert len(context.counts) == 1


@pytest.mark.parametrize("signatures_only", [False, True])
def test_skeleton_compaction_preserves_async_methods_parameters_and_globals(
    signatures_only: bool,
) -> None:
    source = (
        "payload = " + repr("long documentation " * 1000) + "\n"
        "class Client:\n"
        "    async def fetch(self, url: str, *, mode: str = 'safe') -> str:\n"
        "        return payload\n"
    )
    compact = compact_skeleton_source(source, 256, signatures_only=signatures_only)
    tree = ast.parse(compact)
    assert len(compact) < 1000
    assert isinstance(tree.body[0], ast.Assign)
    target = tree.body[0].targets[0]
    assert isinstance(target, ast.Name)
    assert target.id == "payload"
    cls = tree.body[1]
    assert isinstance(cls, ast.ClassDef)
    assert cls.name == "Client"
    function = cls.body[0]
    assert isinstance(function, ast.AsyncFunctionDef)
    assert function.name == "fetch"
    assert [arg.arg for arg in function.args.args] == ["self", "url"]
    assert [arg.arg for arg in function.args.kwonlyargs] == ["mode"]
    if signatures_only:
        assert function.args.args[1].annotation is None
    else:
        assert function.args.args[1].annotation is not None


def test_multiline_literal_compaction_keeps_valid_syntax_unicode_and_original_line_locations() -> (
    None
):
    source = (
        "label = '\u0442\u0435\u043a\u0441\u0442'\n"
        'documentation = """' + ("long line of API documentation\n" * 200) + '""" + label\n'
        "async def fix(argument):\n"
        "    return argument\n"
    )
    compact = compact_localization_literals(source, 256)
    original_tree = ast.parse(source)
    compact_tree = ast.parse(compact)
    assert len(compact) < len(source) // 3
    assert compact.count("\n") == source.count("\n")
    assert compact_tree.body[-1].lineno == original_tree.body[-1].lineno
    assert compact.endswith("async def fix(argument):\n    return argument\n")


def test_ordinary_literals_are_not_changed() -> None:
    code = "value = 'short'\nraw = b'bytes'\ntemplate = f'{value}'\n"
    assert compact_localization_literals(code, 256) == code


def test_oversized_skeleton_and_fine_localization_views_leave_source_and_line_map_intact(
    context: AgentlessContext,
) -> None:
    source = (
        "payload = " + repr("documentation " * 7000) + "\ndef edit(target):\n    return target\n"
    )

    def native_context(file_contents: dict[str, str]) -> tuple[str, dict[str, list[int]]]:
        return file_contents["file.py"], {"file.py": [1, 2, 3]}

    fl = SimpleNamespace(
        get_skeleton=lambda code: code,
        construct_topn_file_context=native_context,
    )
    selection = SimpleNamespace()
    context.install_localization(fl, selection)
    skeleton = fl.get_skeleton(source)
    original_files = {"file.py": source}
    fine, intervals = fl.construct_topn_file_context(original_files)
    assert context.count(skeleton) <= AGENTLESS_CONTEXT_POLICY["skeleton_tokens"]
    assert len(fine) < len(source)
    assert intervals == {"file.py": [1, 2, 3]}
    assert original_files["file.py"] == source
    assert context.stats["compacted_skeletons"] == 1
    assert context.stats["compacted_localization_views"] == 1
    assert selection.num_tokens_from_messages("issue") == context.count("issue")
