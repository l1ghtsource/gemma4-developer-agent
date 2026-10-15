import json
from typing import Any

import pytest

from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.retention import check_table_retention


def edit(old: str, new: str, path: str = "README.md") -> dict[str, Any]:
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps(
                        {"filepath": path, "old_string": old, "new_string": new}
                    ),
                }
            }
        ],
    }


@pytest.mark.parametrize("path", ["README.md", "/workspace/docs/options.markdown"])
def test_insertion_preserves_independent_columns(path: str) -> None:
    check_table_retention(
        "Add an italic attribute.",
        edit("|red|bold|\n|blue|blink|", "|red|bold|\n|blue|blink|\n||italic|", path),
    )


@pytest.mark.parametrize("new", ["|red|bold|\n|blue|italic|", "|red|bold blink|\n|blue|italic|"])
def test_new_attribute_does_not_authorize_losing_an_option(new: str) -> None:
    with pytest.raises(ValueError, match="blink"):
        check_table_retention("Add an italic attribute.", edit("|red|bold|\n|blue|blink|", new))


@pytest.mark.parametrize("issue", ["Rename blink to italic.", "The blink option must be removed."])
def test_explicit_named_change_can_remove_old_option(issue: str) -> None:
    check_table_retention(issue, edit("|blue|blink|", "|blue|italic|"))


@pytest.mark.parametrize(
    "issue",
    [
        "Remove the old command. Add italic; leave other attributes available.",
        "Remove the old command; keep blink available.",
        "Remove the old command, preserving blink.",
        "Do not remove blink. Add italic.",
        "Never rename blink to italic.",
        "Don't remove the blink option.",
    ],
)
def test_unrelated_or_negated_removal_directive_does_not_justify_loss(issue: str) -> None:
    with pytest.raises(ValueError, match="blink"):
        check_table_retention(
            issue,
            edit("|blue|blink|", "|blue|italic|"),
        )


def test_headers_are_not_documented_options() -> None:
    check_table_retention(
        "Use clearer table headings.",
        edit("|Color|Attribute|\n|---|---|\n|red|bold|", "|Name|Setting|\n|---|---|\n|red|bold|"),
    )


def test_guard_scope_is_declared_and_does_not_change_historical_defaults() -> None:
    assert not NaturalSettings().protect_documented_options
    check_table_retention("Fix an expression.", edit("a | b", "a & b", "source.py"))
    check_table_retention("Clarify documentation.", edit("Old sentence.", "New sentence."))


@pytest.mark.parametrize("missing", ["filepath", "old_string", "new_string"])
def test_invalid_arguments_remain_owned_by_the_public_tool_adapter(missing: str) -> None:
    message = edit("|blue|blink|", "|blue|italic|")
    function = message["tool_calls"][0]["function"]
    arguments = json.loads(function["arguments"])
    arguments[missing] = None
    function["arguments"] = json.dumps(arguments)
    check_table_retention("Add italic.", message)


def test_historical_parsed_arguments_get_the_same_retention_decision() -> None:
    message = edit("|blue|blink|", "|blue|italic|")
    function = message["tool_calls"][0]["function"]
    function["arguments"] = json.loads(function["arguments"])
    with pytest.raises(ValueError, match="blink"):
        check_table_retention("Add italic.", message)
