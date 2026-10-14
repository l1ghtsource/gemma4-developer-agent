import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    NaturalTraceVerdict,
    check_generation_lineage,
    check_observation_claims,
    check_pending_budget,
    check_trajectory_reasoning,
    literal_edit_effects,
    natural_student_messages,
    normalize_response,
    public_prefix,
    public_reasoning_effort,
    replay_generated,
    require_natural_acceptance,
    require_terminal_path,
    require_terminal_targets,
    review_request,
)
from gemma4_agent.trajectories.natural_factory import audit_review_answer
from gemma4_agent.trajectories.natural_report import natural_checkpoints, natural_provider_cost


@pytest.fixture
def task() -> dict[str, Any]:
    return {
        "instance_id": "example-1",
        "repo": "owner/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Fix the return value and document the option.",
        "hints_text": "PRIVATE_HINT",
        "patch": "PRIVATE_PATCH",
        "test_patch": "PRIVATE_TEST",
    }


@pytest.fixture
def assistant() -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": "The issue names the return value; I need the actual implementation before editing it.",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"filepath": "api.py"}'},
            }
        ],
    }


def payload(message: dict[str, Any]) -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": "tool_calls", "message": message}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }


def test_public_prefix_never_receives_privileged_teacher_fields(task: dict[str, Any]) -> None:
    prefix = public_prefix(task, "public policy")
    assert task["problem_statement"] in prefix[1]["content"]
    assert "PRIVATE" not in json.dumps(prefix)
    assert [m["role"] for m in prefix] == ["system", "user"]


def test_listing_cannot_prove_unseen_model_names(task: dict[str, Any]) -> None:
    prefix = [
        *public_prefix(task, "policy"),
        {"role": "tool", "content": "models.py migrations/0003_alter_cookiegroup_varname.py"},
    ]
    with pytest.raises(ValueError, match="CookieGroup"):
        check_observation_claims(
            prefix,
            {
                "reasoning_content": "The listing confirms CookieGroup and LogItem are defined in models.py."
            },
        )
    check_observation_claims(
        prefix,
        {
            "reasoning_content": "The migration filename suggests CookieGroup may exist; I will inspect the models."
        },
    )


def test_observed_names_need_tool_evidence_not_prior_assistant_claims(task: dict[str, Any]) -> None:
    claim = {"reasoning_content": "The source shows CookieGroup is defined here."}
    prefix = [
        *public_prefix(task, "policy"),
        {"role": "assistant", "content": "CookieGroup exists."},
    ]
    with pytest.raises(ValueError, match="CookieGroup"):
        check_observation_claims(prefix, claim)
    check_observation_claims(
        [*prefix, {"role": "tool", "content": "class CookieGroup: pass"}], claim
    )


def test_quoted_library_source_needs_real_prefix_not_a_passing_conclusion() -> None:
    code = "def __eq__(self, other):\n    return self.func == other.func"
    claim = {
        "reasoning_content": "Actually CPython's WeakMethod.__eq__:\n\n```python\n"
        + code
        + "\n```\nSo equal methods compare equal."
    }
    prefix = [{"role": "user", "content": "Fix method removal."}]
    with pytest.raises(ValueError, match="standard-library implementation"):
        check_observation_claims(prefix, claim)
    with pytest.raises(ValueError, match="standard-library implementation"):
        check_observation_claims([*prefix, {"role": "assistant", "content": code}], claim)
    check_observation_claims(
        [*prefix, {"role": "tool", "content": json.dumps({"content": code})}], claim
    )


@pytest.mark.parametrize("introduction", ["Now implement:", "Hypothetical CPython pseudocode:"])
def test_library_guard_preserves_proposed_code_and_explicit_pseudocode(introduction: str) -> None:
    check_observation_claims(
        [{"role": "user", "content": "Fix removal."}],
        {"reasoning_content": introduction + "\n\n```python\ndef new():\n    pass\n```"},
    )


def test_lint_grade_does_not_hide_actual_error(task: dict[str, Any]) -> None:
    action = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "lint",
                "function": {
                    "name": "run_command",
                    "arguments": {"command": "python -m pylint src | tail -5"},
                },
            }
        ],
    }
    prefix = [
        *public_prefix(task, "policy"),
        action,
        {
            "role": "tool",
            "tool_call_id": "lint",
            "content": "pylintrc:1:0: E0015: Unrecognized option\nYour code has been rated at10.00/10",
        },
    ]
    with pytest.raises(ValueError, match="Pylint success"):
        check_observation_claims(
            prefix, {"reasoning_content": "Pylint passed and tests are green."}
        )
    check_observation_claims(
        prefix,
        {
            "reasoning_content": "Pylint reported an unrecognized-option error despite the10.00/10 grade."
        },
    )


def test_reasoning_is_actual_provider_text_not_reconstructed(assistant: dict[str, Any]) -> None:
    raw = deepcopy(assistant)
    raw["reasoning"] = raw.pop("reasoning_content")
    assert (
        normalize_response(payload(raw), {"read_file"}, final=False, minimum_reasoning=40)
        == assistant
    )


@pytest.mark.parametrize(
    "mutation", ["missing_reasoning", "truncated", "multiple_actions", "unknown_tool"]
)
def test_bad_generation_rejects_without_inventing_reasoning(
    assistant: dict[str, Any], mutation: str
) -> None:
    data = payload(deepcopy(assistant))
    message = data["choices"][0]["message"]
    if mutation == "missing_reasoning":
        message.pop("reasoning_content")
    elif mutation == "truncated":
        data["choices"][0]["finish_reason"] = "length"
    elif mutation == "multiple_actions":
        message["tool_calls"] *= 2
    else:
        message["tool_calls"][0]["function"]["name"] = "private_tool"
    with pytest.raises(ValueError, match=r"substantive|truncated|contract"):
        normalize_response(data, {"read_file"}, final=False, minimum_reasoning=40)


@pytest.mark.parametrize(
    "mutation", ["future_in_request", "rewritten_reasoning", "changed_tool_schema"]
)
def test_generation_audit_catches_hindsight_and_target_rewrites(
    tmp_path: Path, task: dict[str, Any], assistant: dict[str, Any], mutation: str
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    prefix = public_prefix(task, "policy")
    calls = [
        {
            "request": {"messages": deepcopy(prefix), "tools": deepcopy(tools)},
            "response": payload(assistant),
        }
    ]
    if mutation == "future_in_request":
        calls[0]["request"]["messages"].append(
            {"role": "user", "content": "Future output was PASS"}
        )
    elif mutation == "rewritten_reasoning":
        calls[0]["response"]["choices"][0]["message"] = deepcopy(assistant)
        calls[0]["response"]["choices"][0]["message"]["reasoning_content"] = (
            "This is an independently rewritten explanation that must not replace the real response."
        )
    else:
        calls[0]["request"]["tools"] = []
    with gzip.open(tmp_path / "provider.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(calls[0]) + "\n")
    with pytest.raises(ValueError, match=r"context|bytes|declarations"):
        check_generation_lineage(
            tmp_path, [*prefix, assistant], tools, "policy", task, NaturalSettings()
        )


@pytest.mark.parametrize("actual_effort", ["low", "high"])
def test_generation_audit_checks_actual_adaptive_effort(
    tmp_path: Path, task: dict, assistant: dict, actual_effort: str
) -> None:
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    prefix = public_prefix(task, "policy")
    call = {
        "request": {
            "messages": prefix,
            "tools": tools,
            "chat_template_kwargs": {"reasoning_effort": actual_effort},
        },
        "response": payload(assistant),
    }
    with gzip.open(tmp_path / "provider.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(call) + "\n")
    settings = NaturalSettings(reasoning_allocation="observation_adaptive")
    if actual_effort == "high":
        with pytest.raises(ValueError, match="thinking allocation"):
            check_generation_lineage(
                tmp_path, [*prefix, assistant], tools, "policy", task, settings
            )
    else:
        check_generation_lineage(tmp_path, [*prefix, assistant], tools, "policy", task, settings)


def test_fresh_replay_preserves_reasoning_but_executes_observations(
    task: dict[str, Any], assistant: dict[str, Any]
) -> None:
    original = {
        "tool": "read_file",
        "arguments": {"filepath": "api.py"},
        "result": {"status": "ok", "content": "old observation"},
    }
    messages = [
        *public_prefix(task, "policy"),
        assistant,
        {"role": "tool", "content": json.dumps(original["result"])},
    ]
    fresh, seconds = replay_generated(
        messages,
        {"read_file": lambda **_: {"status": "ok", "content": "fresh actual observation"}},
        [original],
    )
    assert fresh[2] == assistant
    assert json.loads(fresh[3]["content"])["content"] == "fresh actual observation"
    assert seconds >= 0


def test_replay_rejects_new_error(task: dict[str, Any], assistant: dict[str, Any]) -> None:
    original = {
        "tool": "read_file",
        "arguments": {"filepath": "api.py"},
        "result": {"status": "ok"},
    }
    with pytest.raises(ValueError, match="Replay tool action failed"):
        replay_generated(
            [*public_prefix(task, "policy"), assistant],
            {"read_file": lambda **_: {"status": "error", "error_type": "MissingFile"}},
            [original],
        )


def test_prefix_critic_never_sees_pending_result_or_future(
    task: dict[str, Any], assistant: dict[str, Any]
) -> None:
    messages = [
        *public_prefix(task, "policy"),
        assistant,
        {"role": "tool", "content": "FUTURE_RESULT"},
        {"role": "assistant", "content": "FUTURE_FINAL"},
    ]
    request = review_request(task["problem_statement"], messages, "critic", prefix_index=2)
    assert "FUTURE_RESULT" not in json.dumps(request)
    assert "FUTURE_FINAL" not in json.dumps(request)
    assert (
        assistant["reasoning_content"]
        in json.loads(request[-1]["content"])["pending_generated_message"]["reasoning_content"]
    )


def test_complete_review_uses_literal_numbered_issue_lines(task: dict[str, Any]) -> None:
    issue = "Fix {placeholder}.\r\nDocument `option={value}`.\n"
    request = review_request(issue, public_prefix(task, "policy"), "critic")
    actual = json.loads(request[-1]["content"])
    assert actual["original_issue"] == issue
    assert actual["numbered_issue_lines"] == [
        {"line": 1, "text": "Fix {placeholder}."},
        {"line": 2, "text": "Document `option={value}`."},
    ]
    assert [row["message_index"] for row in actual["actual_messages"]] == [0, 1]


def test_pending_edit_effects_expose_lost_names_without_mutating_solver_text() -> None:
    message = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "edit",
                "function": {
                    "name": "edit_file",
                    "arguments": json.dumps(
                        {
                            "filepath": "README.md",
                            "old_string": "| `underline` |\n| `blink` |",
                            "new_string": "| `italic` |\n| `underline` |",
                        }
                    ),
                },
            }
        ],
    }
    original = deepcopy(message)
    effect = literal_edit_effects(message)[0]
    assert effect["literal_identifiers_removed_from_fragment"] == ["blink"]
    assert effect["literal_identifiers_added_to_fragment"] == ["italic"]
    assert message == original
    request = review_request(
        "Add italic.",
        [{"role": "system", "content": "policy"}, {"role": "user", "content": "issue"}, message],
        "critic",
        prefix_index=2,
    )
    payload = json.loads(request[-1]["content"])
    assert payload["pending_generated_message"]["message_index"] == 2
    assert payload["pending_literal_edit_effects"] == [effect]


def test_complete_review_cannot_cite_lines_outside_original_issue(task: dict[str, Any]) -> None:
    verdict = NaturalTraceVerdict(
        decision="accept",
        obligations=[
            {
                "issue_start_line": 1,
                "issue_end_line": 2,
                "status": "fulfilled",
                "evidence_message_indices": [2],
                "explanation": "A supported edit implements the request.",
            }
        ],
        reasoning_matches_actions=True,
        reasoning_is_substantive=True,
        observed_claims_supported=True,
        checks_meaningful=True,
        checks_not_weakened_to_match_implementation=True,
        no_solution_extraction=True,
        problems=[],
    )
    with pytest.raises(ValueError, match="invented"):
        require_natural_acceptance(
            verdict,
            task["problem_statement"],
            [*public_prefix(task, "policy"), {"role": "assistant", "content": "edited"}],
        )


@pytest.mark.parametrize("status", ["unfulfilled", "unverified"])
def test_native_pass_cannot_excuse_missing_required_work(task: dict[str, Any], status: str) -> None:
    verdict = NaturalTraceVerdict(
        decision="accept",
        obligations=[
            {
                "issue_start_line": 1,
                "issue_end_line": 1,
                "status": status,
                "evidence_message_indices": [],
                "explanation": "No docs change was performed.",
            }
        ],
        reasoning_matches_actions=True,
        reasoning_is_substantive=True,
        observed_claims_supported=True,
        checks_meaningful=True,
        checks_not_weakened_to_match_implementation=True,
        no_solution_extraction=True,
        problems=[],
    )
    with pytest.raises(ValueError, match="missing or unverified"):
        require_natural_acceptance(
            verdict, task["problem_statement"], public_prefix(task, "policy")
        )


def test_saved_critic_answer_is_bound_to_provider_bytes(tmp_path: Path) -> None:
    (tmp_path / "answer.txt").write_text('{"decision":"accept"}')
    with gzip.open(tmp_path / "provider.jsonl.gz", "wt") as stream:
        stream.write(json.dumps({"response": payload({"content": '{"decision":"reject"}'})}) + "\n")
    with pytest.raises(ValueError, match="actual provider"):
        audit_review_answer(tmp_path)


class CountingTokenizer:
    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        length = len(json.dumps(messages)) + len(json.dumps(kwargs.get("tools", [])))
        return [0] * (length + int(kwargs.get("add_generation_prompt", False)))


def test_pending_budget_counts_reasoning_without_fake_tool_result(
    task: dict[str, Any], assistant: dict[str, Any]
) -> None:
    config = CollectionConfig(docker_host="unix:///tmp/docker.sock", gemma_tokenizer="local")
    prefix = public_prefix(task, "policy")
    check_pending_budget(CountingTokenizer(), prefix, assistant, [], config, 0)
    strict = config.model_copy(
        update={"student": config.student.model_copy(update={"generated_tokens": 1})}
    )
    with pytest.raises(ValueError, match="generated_tokens"):
        check_pending_budget(CountingTokenizer(), prefix, assistant, [], strict, 0)
    assert len(prefix) == 2


@pytest.fixture
def natural_checkpoint(tmp_path: Path, task: dict[str, Any]) -> tuple[Path, str]:
    iid = task["instance_id"]
    directory = tmp_path / "artifacts" / iid / "public-0"
    directory.mkdir(parents=True)
    (directory / "sft.json").write_text(json.dumps({"instance_id": iid, "diagnostic_only": True}))
    (directory.parent / "result.json").write_text(
        json.dumps(
            {
                "instance_id": iid,
                "diagnostic_only": True,
                "accepted": True,
                "public_attempts": [{"attempt": 0, "accepted": True}],
                "final_independent_audit": True,
                "sft": str(directory / "sft.json"),
            }
        )
    )
    return tmp_path, iid


def test_natural_report_keeps_pending_denominator(natural_checkpoint: tuple[Path, str]) -> None:
    output, iid = natural_checkpoint
    rows = natural_checkpoints(output, [iid, "pending-2"], diagnostic_only=True)
    assert [r["observed"] for r in rows] == [True, False]
    assert sum(r["accepted"] for r in rows) == 1


def test_natural_report_cannot_promote_diagnostic_record(
    natural_checkpoint: tuple[Path, str],
) -> None:
    output, iid = natural_checkpoint
    with pytest.raises(ValueError, match="diagnostic scope"):
        natural_checkpoints(output, [iid], diagnostic_only=False)


def test_natural_report_cannot_import_unrelated_run_record(
    natural_checkpoint: tuple[Path, str],
) -> None:
    output, iid = natural_checkpoint
    checkpoint = output / "artifacts" / iid / "result.json"
    result = json.loads(checkpoint.read_text())
    result["sft"] = str(output / "other-run/sft.json")
    checkpoint.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="outside its registered"):
        natural_checkpoints(output, [iid], diagnostic_only=True)


def test_natural_report_rejects_duplicate_cohort_ids(
    natural_checkpoint: tuple[Path, str],
) -> None:
    output, iid = natural_checkpoint
    with pytest.raises(ValueError, match="duplicate IDs"):
        natural_checkpoints(output, [iid, iid], diagnostic_only=True)


def test_navigation_can_omit_thinking_but_trace_requires_actual_reasoning(
    assistant: dict[str, Any],
) -> None:
    navigation = deepcopy(assistant)
    navigation.pop("reasoning_content")
    actual = normalize_response(
        payload(navigation), {"read_file"}, final=False, minimum_reasoning=0
    )
    assert "reasoning_content" not in actual

    class WordTokenizer:
        def encode(self, text: str, **_: Any) -> list[int]:
            return [0] * len(text.split())

    settings = NaturalSettings(minimum_trajectory_reasoning_tokens=10)
    assert check_trajectory_reasoning(WordTokenizer(), [actual, assistant], settings) >= 10
    with pytest.raises(ValueError, match="insufficient actual native reasoning"):
        check_trajectory_reasoning(WordTokenizer(), [actual], settings)


@pytest.mark.parametrize("unfinished", [False, True])
def test_costed_format_rejection_is_distinct_from_interrupted_request(
    tmp_path: Path, unfinished: bool
) -> None:
    directory = tmp_path / "artifacts/example/public-0"
    directory.mkdir(parents=True)
    with gzip.open(directory / "provider.jsonl.gz", "wt") as stream:
        stream.write(
            json.dumps({"response": payload({"content": "bad format"}), "wall_s": 1}) + "\n"
        )
    with gzip.open(directory / "requests.jsonl.gz", "wt") as stream:
        for _ in range(1 + int(unfinished)):
            stream.write("{}\n")
    (directory / "solve.json").write_text(
        json.dumps(
            {
                "error": "local format rejection",
                "provider": {
                    "usage_complete": not unfinished,
                    "n_requests": 1 + int(unfinished),
                    "n_calls": 1,
                    "unfinished_requests": int(unfinished),
                },
            }
        )
    )
    cost = natural_provider_cost(tmp_path)
    assert cost["prompt_tokens_known"] == 100
    assert cost["complete_cost"] == (not unfinished)
    assert bool(cost["unfinished_requests"]) == unfinished


def test_student_transcoding_preserves_all_pre_action_text_and_real_observations(
    assistant: dict[str, Any],
) -> None:
    original = deepcopy(assistant)
    original["content"] = "The current read will show the implementation before an edit."
    observation = {"role": "tool", "content": "ACTUAL OBSERVATION", "tool_call_id": "call_0"}
    messages = [original, observation]
    converted, transformations = natural_student_messages(messages)
    assert converted[0]["reasoning_content"] == (
        original["reasoning_content"] + "\n\n" + original["content"]
    )
    assert converted[0]["content"] == ""
    assert converted[1] == observation
    assert messages[0] == original
    assert transformations[0]["operation"] == "pre_action_commentary_to_thought"


def test_student_transcoding_does_not_drop_native_final_reasoning() -> None:
    final = {
        "role": "assistant",
        "reasoning_content": "The behavior and selected regression tests passed; state that scope exactly.",
        "content": "Fixed the behavior; selected tests passed.",
    }
    converted, transformations = natural_student_messages([final])
    assert converted[0]["content"] == (
        "<|channel>thought\n" + final["reasoning_content"] + "\n<channel|>" + final["content"]
    )
    assert converted[0]["reasoning_content"] == final["reasoning_content"]
    assert transformations[0]["operation"] == "final_native_reasoning_channel"


@pytest.fixture
def terminal_messages() -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "submit_1",
                    "function": {"name": "submit_patch", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "submit_1", "content": "Actual submitted diff"},
        {"role": "assistant", "content": "Fixed the requested behavior; selected checks passed."},
    ]


def test_terminal_export_requires_final_completion_targets(terminal_messages: list[dict]) -> None:
    record = {
        "messages": terminal_messages,
        "encoding": {"input_ids": [3, 7], "labels": [-100, 7], "loss_mask": [0, 1]},
    }
    require_terminal_targets(record, 7)
    record["encoding"]["labels"][-1] = -100
    record["encoding"]["loss_mask"][-1] = 0
    with pytest.raises(ValueError, match="supervised closing"):
        require_terminal_targets(record, 7)


def test_terminal_stop_is_supervised_before_the_trailing_newline(
    terminal_messages: list[dict],
) -> None:
    record = {
        "messages": terminal_messages,
        "encoding": {"input_ids": [3, 7, 107], "labels": [-100, -100, 107], "loss_mask": [0, 0, 1]},
    }
    with pytest.raises(ValueError, match="supervised closing"):
        require_terminal_targets(record, 7)
    record["encoding"]["labels"][1] = 7
    record["encoding"]["loss_mask"][1] = 1
    require_terminal_targets(record, 7)


@pytest.mark.parametrize(
    ("tool", "result", "expected"),
    [
        ("read_file", {"status": "ok", "content": "Actual source"}, "high"),
        ("edit_file", {"status": "ok"}, "low"),
        ("run_command", {"exit_code": 0, "stdout": "Selected checks passed"}, "low"),
        ("run_command", {"exit_code": 1, "stderr": "Actual AssertionError"}, "high"),
    ],
)
def test_adaptive_thinking_uses_only_actual_observed_state(
    task: dict, tool: str, result: dict, expected: str
) -> None:
    settings = NaturalSettings(reasoning_allocation="observation_adaptive")
    prefix = public_prefix(task, "policy")
    assert public_reasoning_effort(settings, prefix, final=False) == "low"
    messages = [
        *prefix,
        {"role": "assistant", "tool_calls": [{"function": {"name": tool}}]},
        {"role": "tool", "content": json.dumps(result)},
    ]
    assert public_reasoning_effort(settings, messages, final=False) == expected
    assert public_reasoning_effort(settings, messages, final=True) == "low"
    assert public_reasoning_effort(NaturalSettings(), messages, final=True) == "high"


@pytest.mark.parametrize("defect", ["missing_final", "repeated_submit", "after_submit", "wrong_id"])
def test_terminal_path_rejects_unfinished_and_continuing_traces(
    terminal_messages: list[dict], defect: str
) -> None:
    if defect == "missing_final":
        terminal_messages.pop()
    elif defect == "repeated_submit":
        terminal_messages.insert(0, deepcopy(terminal_messages[0]))
    elif defect == "after_submit":
        later = deepcopy(terminal_messages[0])
        later["tool_calls"][0]["function"]["name"] = "run_command"
        terminal_messages.insert(-1, later)
    else:
        terminal_messages[-2]["tool_call_id"] = "unrelated_observation"
    with pytest.raises(ValueError, match=r"terminal|submit once|submission observation"):
        require_terminal_path(terminal_messages)
