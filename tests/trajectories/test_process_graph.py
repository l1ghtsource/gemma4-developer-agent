import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from gemma4_agent.trajectories import process_graph_audit as audit_module
from gemma4_agent.trajectories import process_graph_rollout as runtime
from gemma4_agent.trajectories.contracts import CollectionConfig, StudentLimits, append_json
from gemma4_agent.trajectories.natural import NaturalSettings
from gemma4_agent.trajectories.process_graph import (
    GraphCritique,
    ProcessGraph,
    WindowAssessment,
    assess_window,
    frontier,
    graph_actor_request,
    private_answer,
    private_graph_request,
    response_usage,
    select_window,
)
from gemma4_agent.trajectories.provider import CapturedClient, ProviderCapture
from gemma4_agent.trajectories.sandbox import CommandResult
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


@pytest.fixture
def graph_data() -> dict[str, Any]:
    return {
        "nodes": [
            {
                "id": "n0",
                "kind": "inspect",
                "prerequisites": [],
                "goal": "Inspect the reported behavior in public source.",
                "criterion": "Relevant source is displayed.",
            },
            {
                "id": "n1",
                "kind": "reproduce",
                "prerequisites": ["n0"],
                "goal": "Run a small public behavior probe.",
                "criterion": "Actual probe output shows the reported behavior.",
            },
            {
                "id": "n2",
                "kind": "diagnose",
                "prerequisites": ["n0", "n1"],
                "goal": "Check the mechanism suggested by the observed probe.",
                "criterion": "The observed source and probe establish the mechanism.",
            },
            {
                "id": "n3",
                "kind": "edit",
                "prerequisites": ["n2"],
                "goal": "Implement the minimal observed correction.",
                "criterion": "The actual source edit corrects the observed mechanism.",
            },
            {
                "id": "n4",
                "kind": "validate",
                "prerequisites": ["n3"],
                "goal": "Run a focused regression and boundary check.",
                "criterion": "Actual checks after the edit show the required behavior.",
            },
        ]
    }


def payload(content: Any, *, used: int = 20) -> dict[str, Any]:
    return {
        "id": "original",
        "usage": {"prompt_tokens": 50, "completion_tokens": used},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(content)},
            }
        ],
    }


@pytest.mark.parametrize(
    "change", ["cycle", "unknown", "duplicate", "missing_kind", "premature_edit", "long_goal"]
)
def test_graph_refuses_invalid_dependencies(graph_data: dict[str, Any], change: str) -> None:
    data = deepcopy(graph_data)
    if change == "cycle":
        data["nodes"][0]["prerequisites"] = ["n4"]
    elif change == "unknown":
        data["nodes"][1]["prerequisites"] = ["missing"]
    elif change == "duplicate":
        data["nodes"][1]["id"] = "n0"
    elif change == "missing_kind":
        data["nodes"][1]["kind"] = "inspect"
    elif change == "premature_edit":
        data["nodes"][3]["prerequisites"] = ["n0"]
    else:
        data["nodes"][0]["goal"] = "word " * 91
    with pytest.raises(ValueError, match="Process graph"):
        ProcessGraph.model_validate(data)


def test_frontier_follows_only_established_nodes(graph_data: dict[str, Any]) -> None:
    graph = ProcessGraph.model_validate(graph_data)
    assert [n.id for n in frontier(graph, {})] == ["n0"]
    assert [n.id for n in frontier(graph, {"n0": 3})] == ["n1"]
    with pytest.raises(ValueError, match="unknown"):
        frontier(graph, {"invented": 0})


def test_actor_goal_is_temporary_and_final_is_unhinted() -> None:
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    settings = NaturalSettings(teaching_mode="unassisted")
    messages = [{"role": "system", "content": "PUBLIC"}, {"role": "user", "content": "ISSUE"}]
    original = deepcopy(messages)
    request = graph_actor_request(
        config,
        settings,
        messages,
        [],
        goal="Inspect original public source.",
        final=False,
        selected_used=7800,
        factory_remaining=1000,
    )
    assert request["max_tokens"] == 136
    assert request["messages"][0]["content"].endswith("one existing SDK action.")
    assert messages == original
    final = graph_actor_request(
        config,
        settings,
        messages,
        [],
        goal=None,
        final=True,
        selected_used=8000,
        factory_remaining=1000,
    )
    assert final["messages"] == messages
    assert final["max_tokens"] == 192
    assert "tools" not in final
    with pytest.raises(ValueError, match="exhausted"):
        graph_actor_request(
            config,
            settings,
            messages,
            [],
            goal=None,
            final=False,
            selected_used=8000,
            factory_remaining=1000,
        )


@pytest.mark.parametrize(
    "fault", ["duplicate_key", "truncated", "conflicting_reasoning", "unknown_usage", "extra_field"]
)
def test_private_responses_preserve_and_refuse(fault: str) -> None:
    response = payload({"approved": True, "reason": "Original reason"})
    if fault == "duplicate_key":
        response["choices"][0]["message"]["content"] = (
            '{"approved":true,"approved":false,"reason":"x"}'
        )
    elif fault == "truncated":
        response["choices"][0]["finish_reason"] = "length"
    elif fault == "conflicting_reasoning":
        response["choices"][0]["message"].update(reasoning="A", reasoning_content="B")
    elif fault == "unknown_usage":
        response["usage"]["completion_tokens"] = None
    else:
        response["choices"][0]["message"]["content"] = '{"approved":true,"reason":"x","extra":1}'
    with pytest.raises(ValueError, match=r"JSON key|truncated|conflicting|usage|Extra inputs"):
        private_answer(response, GraphCritique)


def test_all_private_wires_are_closed() -> None:
    config = CollectionConfig(docker_host="unused", gemma_tokenizer="unused")
    for stage in ("graph", "critique"):
        request = private_graph_request(
            config, "Private policy", stage, {"original": "unchanged"}, 1000
        )
        assert request["max_tokens"] == 1000
        assert request["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
        assert "tools" not in request
    with pytest.raises(ValueError, match="remaining"):
        private_graph_request(config, "policy", "graph", {}, 511)


@pytest.fixture
def window() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    messages = [
        {"role": "system", "content": "Policy"},
        {"role": "user", "content": "Reported issue"},
        {"role": "assistant", "reasoning_content": "Inspect the source.", "content": ""},
        {"role": "tool", "content": "Actual source is displayed."},
    ]
    assessment = {
        "grounding": {
            "m2": {
                "assistant_index": 2,
                "grounded": True,
                "reason": "An investigation intention",
                "evidence": [],
            }
        },
        "established": [
            {
                "node_id": "n0",
                "after_message": 3,
                "evidence": [{"source_id": "m3-s0", "first_line": 1, "last_line": 1}],
            }
        ],
    }
    return messages, assessment


@pytest.mark.parametrize(
    "fault",
    ["future", "assistant_evidence", "wrong_quote", "missing_coverage", "premature", "duplicate"],
)
def test_assessment_refuses_bad_causal_evidence(
    graph_data: dict[str, Any], window: tuple[list[dict[str, Any]], dict[str, Any]], fault: str
) -> None:
    messages, data = deepcopy(window)
    if fault == "future":
        data["grounding"]["m2"]["evidence"] = [
            {"source_id": "m3-s0", "first_line": 1, "last_line": 1}
        ]
    elif fault == "assistant_evidence":
        data["established"][0]["evidence"].append(
            {"source_id": "m2-s0", "first_line": 1, "last_line": 1}
        )
    elif fault == "wrong_quote":
        data["established"][0]["evidence"][0]["source_id"] = "m999-s0"
    elif fault == "missing_coverage":
        data["grounding"]["m2"]["assistant_index"] = 4
    elif fault == "premature":
        data["established"][0]["node_id"] = "n3"
    else:
        data["established"].append(deepcopy(data["established"][0]))
    with pytest.raises(ValueError, match=r"Graph|Window|Node"):
        assess_window(
            ProcessGraph.model_validate(graph_data),
            {},
            messages,
            2,
            WindowAssessment.model_validate(data),
        )


def test_assessment_is_not_a_truth_certificate(
    graph_data: dict[str, Any], window: tuple[list[dict[str, Any]], dict[str, Any]]
) -> None:
    messages, data = window
    result = assess_window(
        ProcessGraph.model_validate(graph_data),
        {},
        messages,
        2,
        WindowAssessment.model_validate(data),
    )
    assert result["established"] == {"n0": 3}
    assert result["semantic_truth_proven"] is False


@pytest.mark.parametrize(
    "fault", [None, "future_edit_evidence", "tool_as_diagnosis", "empty_diagnosis"]
)
def test_diagnosis_precedes_edit_without_an_extra_tool_call(
    graph_data: dict[str, Any], fault: str | None
) -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Policy"},
        {"role": "user", "content": "Reported issue"},
        {"role": "assistant", "reasoning_content": "Inspect the implementation."},
        {"role": "tool", "content": "source evidence"},
        {"role": "assistant", "reasoning_content": "Probe that behavior."},
        {"role": "tool", "content": "probe evidence"},
        {
            "role": "assistant",
            "reasoning_content": "The earlier source and probe identify the cause. Apply the bounded correction.",
        },
        {"role": "tool", "content": "edit evidence"},
    ]
    data = {
        "grounding": {
            f"m{i}": {
                "assistant_index": i,
                "grounded": True,
                "reason": "Synthetic original reasoning",
                "evidence": [],
            }
            for i in [2, 4, 6]
        },
        "established": [
            {
                "node_id": node,
                "after_message": boundary,
                "evidence": [{"source_id": f"m{evidence}-s0", "first_line": 1, "last_line": 1}],
            }
            for node, boundary, evidence in [("n0", 3, 3), ("n1", 5, 5), ("n2", 6, 5), ("n3", 7, 7)]
        ],
    }
    if fault == "future_edit_evidence":
        data["established"][2]["evidence"] = [
            {"source_id": "m7-s0", "first_line": 1, "last_line": 1}
        ]
    elif fault == "tool_as_diagnosis":
        data["established"][2]["after_message"] = 7
    elif fault == "empty_diagnosis":
        messages[6]["reasoning_content"] = ""
    if fault is not None:
        with pytest.raises(ValueError, match=r"Diagnosis|Graph evidence"):
            assess_window(
                ProcessGraph.model_validate(graph_data),
                {},
                messages,
                2,
                WindowAssessment.model_validate(data),
            )
    else:
        result = assess_window(
            ProcessGraph.model_validate(graph_data),
            {},
            messages,
            2,
            WindowAssessment.model_validate(data),
        )
        assert result["established"] == {"n0": 3, "n1": 5, "n2": 6, "n3": 7}
        assert not result["semantic_truth_proven"]


def test_select_shortest_progress_with_one_bounded_exploration() -> None:
    def row(name: str, progress: int, cost: int, grounded: bool = True) -> dict[str, Any]:
        return {
            "id": name,
            "error": None,
            "assessment": {"grounded": grounded, "progress": progress},
            "new_completion_tokens": cost,
        }

    assert select_window([row("short", 1, 10), row("long", 2, 50)], 0) == "short"
    assert select_window([row("bad", 2, 1, False), row("good", 1, 50)], 0) == "good"
    assert select_window([row("explore", 0, 10)], 0) == "explore"
    with pytest.raises(ValueError, match="No grounded progress"):
        select_window([row("loop", 0, 1)], 1)


def test_usage_does_not_double_count_reasoning() -> None:
    response = payload({"approved": True, "reason": "fine"}, used=50)
    response["usage"]["completion_tokens_details"] = {"reasoning_tokens": 40}
    assert response_usage(response) == 50


@pytest.fixture
def simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, graph_data: dict[str, Any]
) -> SimpleNamespace:
    task = {
        "instance_id": "new-graph-control",
        "repo": "toy/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Investigate the reported public behavior.",
    }
    patch = "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n@@ -1 +1 @@\n-old\n+new\n"
    hint = ReferenceSolutionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),
        production_reference=patch,
    )
    s = SimpleNamespace(
        task=task,
        patch=patch,
        hint=hint,
        graph=graph_data,
        request_count=0,
        actor_count=0,
        contexts={},
        fault=None,
        injected=False,
        tmp_path=tmp_path,
    )

    class Sandbox:
        def __init__(self) -> None:
            self.containers = {"initial"}
            self.started = 0

        def start(self, *args: Any) -> str:
            self.started += 1
            name = "fork-" + str(self.started)
            self.containers.add(name)
            return name

        def prepare(self, *args: Any) -> None:
            pass

        def stop(self, container: str) -> None:
            self.containers.discard(container)

        def exec(self, *args: Any) -> CommandResult:
            return CommandResult(0, patch, "")

    class Tokenizer:
        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return list(range(len(text.split())))

        def apply_chat_template(self, *args: Any, **kwargs: Any) -> list[int]:
            return list(range(100))

    def context(*args: Any, **kwargs: Any) -> Any:
        container = args[2]
        ctx = SimpleNamespace(
            patch_submitted=False,
            submitted_patch=None,
            container=container,
            stop_agent_session=lambda: None,
        )
        s.contexts[container] = ctx
        return ctx

    def instrument(ctx: Any, directory: Path, **kwargs: Any) -> dict[str, Any]:
        functions = {}
        for name in ("read_file", "run_command", "get_status", "edit_file", "submit_patch"):

            def bind(name: str) -> Any:
                def tool(**arguments: Any) -> dict[str, Any]:
                    result = {"status": "success", "text": "Actual synthetic observation: " + name}
                    if (
                        s.fault == "replay_divergence"
                        and ctx.container == "fork-2"
                        and name == "read_file"
                    ):
                        result["text"] = "Different actual replay output"
                    if name == "submit_patch":
                        ctx.patch_submitted, ctx.submitted_patch = True, patch
                    append_json(
                        directory / "tools.jsonl",
                        {
                            "tool": name,
                            "arguments": arguments,
                            "positional": [],
                            "result": result,
                            "wall_s": 0.01,
                            "origin": "mocked_sdk",
                        },
                    )
                    return result

                return tool

            functions[name] = bind(name)
        return functions

    def dispatch(request: httpx.Request) -> httpx.Response:
        value = json.loads(request.content)
        s.request_count += 1
        raw: dict[str, Any]
        if "response_format" in value:
            stage = value["response_format"]["json_schema"]["name"]
            data = json.loads(value["messages"][1]["content"])
            if stage == "process_graph_graph_v1":
                content = graph_data
            elif stage == "process_graph_critique_v1":
                content = {"approved": s.fault != "bad_graph", "reason": "Synthetic critique"}
            else:
                messages = data["public_messages"]
                established = []
                for number, index in enumerate(
                    i for i, m in enumerate(messages) if m["role"] == "tool"
                ):
                    identifiers = (
                        ["n2", "n3"]
                        if number == 2
                        else ["n" + str(number if number < 2 else 4)]
                        if number < 4
                        else []
                    )
                    for identifier in identifiers:
                        boundary = index - 1 if identifier == "n2" else index
                        if (
                            identifier not in data["previously_established"]
                            and boundary >= data["new_messages_start"]
                        ):
                            evidence_index = index - 2 if identifier == "n2" else index
                            established.append(
                                {
                                    "node_id": identifier,
                                    "after_message": boundary,
                                    "evidence": [
                                        {
                                            "source_id": f"m{evidence_index}-s1",
                                            "first_line": 1,
                                            "last_line": 1,
                                        }
                                    ],
                                }
                            )
                content = {
                    "established": established,
                    "grounding": {
                        f"m{i}": {
                            "assistant_index": i,
                            "grounded": s.fault != "ungrounded",
                            "reason": "Synthetic assessment, not truth",
                            "evidence": [],
                        }
                        for i in range(data["new_messages_start"], len(messages))
                        if messages[i]["role"] == "assistant"
                    },
                }
                first = next(iter(content["grounding"]))
                if s.fault == "future_evidence":
                    content["grounding"][first]["evidence"] = [
                        {"source_id": "m3-s1", "first_line": 1, "last_line": 1}
                    ]
                elif s.fault == "missing_assessment_row":
                    del content["grounding"][first]
                elif s.fault == "retyped_quote":
                    content["grounding"][first]["evidence"] = [
                        {
                            "source_id": "m1-s0",
                            "first_line": 1,
                            "last_line": 1,
                            "quote": "A repaired paraphrase is forbidden",
                        }
                    ]
            raw = {"role": "assistant", "content": json.dumps(content)}
        else:
            s.actor_count += 1
            if s.fault == "unknown" and not s.injected:
                s.injected = True
                raise httpx.ReadTimeout("Synthetic unanswered request", request=request)
            count = sum(m["role"] == "tool" for m in value["messages"])
            names = ["read_file", "run_command", "edit_file", "run_command", "submit_patch"]
            raw = {
                "role": "assistant",
                "content": "Original final λ\r\n" if count == 5 else "",
                "reasoning": ""
                if s.fault == "zero_thinking"
                else "I will inspect the actual public evidence and perform the next bounded check before drawing a conclusion. λ\r\n",
            }
            if count < 5:
                raw["tool_calls"] = [
                    {
                        "id": "call-" + str(s.request_count),
                        "type": "function",
                        "function": {"name": names[count], "arguments": "{}"},
                    }
                ]
            if s.fault == "empty_final" and count == 5:
                raw["content"] = None
        used = (
            10
            if s.fault == "blind_wins"
            and "response_format" not in value
            and "Private collection goal" not in value["messages"][0]["content"]
            and raw.get("tool_calls")
            else 20
        )
        body = {
            "id": "response-" + str(s.request_count),
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": used,
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
            "choices": [
                {"finish_reason": "tool_calls" if raw.get("tool_calls") else "stop", "message": raw}
            ],
        }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(dispatch)
    monkeypatch.setattr(
        ProviderCapture, "client", lambda self: CapturedClient(self, transport=transport)
    )
    monkeypatch.setattr(runtime, "context", context)
    monkeypatch.setattr(runtime, "instrument_tools", instrument)
    monkeypatch.setattr(
        runtime,
        "public_tool_declarations",
        lambda functions: [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
            for n in functions
        ],
    )
    monkeypatch.setattr(runtime, "check_pending_budget", lambda *args: None)
    monkeypatch.setattr(audit_module, "check_pending_budget", lambda *args: None)
    monkeypatch.setattr(runtime, "check_limits", lambda *args: {"passed": True})
    s.sandbox = Sandbox()
    s.tokenizer = Tokenizer()
    s.config = CollectionConfig(
        docker_host="unused", gemma_tokenizer="unused", student=StudentLimits(tool_calls=60)
    )
    s.settings = NaturalSettings(teaching_mode="unassisted", minimum_reasoning_characters=0)
    s.policies = {
        stage: "Synthetic private " + stage for stage in ("graph", "critique", "assessment")
    }
    return s


def run_simulation(s: SimpleNamespace) -> tuple[Path, dict[str, Any]]:
    import asyncio

    output = s.tmp_path / "new-source"
    result = asyncio.run(
        runtime.process_graph_rollout(
            s.config,
            s.settings,
            s.sandbox,
            "initial",
            s.task,
            "Original public policy",
            s.policies,
            output,
            s.tokenizer,
            s.tokenizer,
            teaching_hint=s.hint,
            image="mock-image",
            snapshot=s.tmp_path / "mock.tgz",
            prepare_commands=[],
        )
    )
    return output, result


def test_real_control_flow_and_source_specific_audit(simulation: SimpleNamespace) -> None:
    s = simulation
    directory, result = run_simulation(s)
    assert result["error"] is None
    assert result["submitted"] is True
    assert result["training_qualified"] is False
    proof = audit_module.audit_process_graph_generation(
        s.config,
        s.settings,
        s.task,
        "Original public policy",
        s.policies,
        s.hint,
        directory,
        s.tokenizer,
        s.tokenizer,
    )
    assert proof["complete"] is True
    assert proof["selected_completion_tokens"] == 120
    assert proof["all_actor_completion_tokens"] == 240
    assert s.sandbox.containers == set()
    messages = json.loads((directory / "messages.json").read_bytes())
    assert messages[-1]["content"] == "Original final λ\r\n"
    assert "Private collection goal" not in json.dumps(messages)
    manifest = json.loads((directory / "private-process-graph.json").read_bytes())
    assert len(manifest["windows"]) == 2
    assert manifest["branches"][2]["replay"][0]["matches"] is True


def test_goal_persists_in_guided_windows_but_never_in_blind_or_final_requests(
    simulation: SimpleNamespace,
) -> None:
    directory, result = run_simulation(simulation)
    assert result["error"] is None
    manifest = json.loads((directory / "private-process-graph.json").read_bytes())
    records = {row["id"]: row for row in manifest["branches"]}
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = list(map(json.loads, stream))
    continued_guided = blind = final = 0
    for event, call in zip(manifest["model_events"], calls, strict=True):
        if event["kind"] != "actor":
            continue
        meta = event["context"]
        segment = records[meta["segment"]]
        messages = json.loads((directory / event["branch"] / "messages.json").read_bytes())
        prefix = messages[: meta["message_index"]]
        is_final = prefix[-1].get("name") == "submit_patch"
        expected = segment["mode"] == "goal" and not is_final
        assert (meta["goal"] is not None) == expected
        assert ("Private collection goal" in call["request"]["messages"][0]["content"]) == expected
        assert all("Private collection goal" not in json.dumps(m) for m in messages)
        continued_guided += expected and meta["message_index"] > segment["start"]
        blind += segment["mode"] == "blind" and not is_final
        final += is_final
    assert continued_guided > 0
    assert blind > 0
    assert final > 0


def test_independent_auditor_refuses_goal_omission_after_window_first_response(
    simulation: SimpleNamespace,
) -> None:
    directory, result = run_simulation(simulation)
    assert result["error"] is None
    path = directory / "private-process-graph.json"
    manifest = json.loads(path.read_bytes())
    records = {row["id"]: row for row in manifest["branches"]}
    event = next(
        event
        for event in manifest["model_events"]
        if event["kind"] == "actor"
        and event["context"]["goal"] is not None
        and event["context"]["message_index"] > records[event["context"]["segment"]]["start"]
    )
    event["context"]["goal"] = None
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unregistered/private feedback goal"):
        audit_module.audit_process_graph_generation(
            simulation.config,
            simulation.settings,
            simulation.task,
            "Original public policy",
            simulation.policies,
            simulation.hint,
            directory,
            simulation.tokenizer,
            simulation.tokenizer,
        )


@pytest.mark.parametrize(
    "fault",
    [
        "bad_graph",
        "unknown",
        "empty_final",
        "ungrounded",
        "zero_thinking",
        "future_evidence",
        "missing_assessment_row",
        "retyped_quote",
    ],
)
def test_runtime_retains_failures_without_promotion(
    simulation: SimpleNamespace, fault: str
) -> None:
    simulation.fault = fault
    directory, result = run_simulation(simulation)
    assert result["error"]
    assert result["accepted"] is False
    assert not (directory / "sft.json").exists()
    assert simulation.sandbox.containers <= {"initial"}
    if fault == "unknown":
        assert result["provider"]["unfinished_requests"] == 1
        assert result["provider"]["usage_complete"] is False
        assert (directory / "transport-errors.jsonl").exists()


def test_nondeterministic_replay_never_becomes_an_observation(simulation: SimpleNamespace) -> None:
    s = simulation
    s.fault = "replay_divergence"
    directory, result = run_simulation(s)
    assert result["error"] is None
    manifest = json.loads((directory / "private-process-graph.json").read_bytes())
    assert manifest["windows"][1]["fork_error"]
    assert "Different actual replay output" not in (directory / "messages.json").read_text()
    assert "Different actual replay output" in (directory / "branch-2/tools.jsonl").read_text()
    proof = audit_module.audit_process_graph_generation(
        s.config,
        s.settings,
        s.task,
        "Original public policy",
        s.policies,
        s.hint,
        directory,
        s.tokenizer,
        s.tokenizer,
    )
    assert proof["complete"] is True


def test_blind_branch_can_win_and_keep_actual_multi_context_ancestry(
    simulation: SimpleNamespace,
) -> None:
    s = simulation
    s.fault = "blind_wins"
    directory, result = run_simulation(s)
    assert result["error"] is None
    manifest = json.loads((directory / "private-process-graph.json").read_bytes())
    assert manifest["windows"][0]["selected"] == "branch-1-w0"
    assert manifest["windows"][1]["selected"] == "branch-2-w1"
    assert {r["branch"] for r in manifest["selected_origins"]} == {"branch-1", "branch-2"}
    proof = audit_module.audit_process_graph_generation(
        s.config,
        s.settings,
        s.task,
        "Original public policy",
        s.policies,
        s.hint,
        directory,
        s.tokenizer,
        s.tokenizer,
    )
    assert proof["complete"] is True
    assert proof["selected_completion_tokens"] == 70


@pytest.mark.parametrize(
    "fault", ["native_text", "observation", "cost", "selected_origin", "choice"]
)
def test_independent_audit_catches_corruption(simulation: SimpleNamespace, fault: str) -> None:
    s = simulation
    directory, result = run_simulation(s)
    assert result["error"] is None
    if fault in {"native_text", "observation"}:
        path = directory / "branch-0/messages.json"
        data = json.loads(path.read_bytes())
        data[2 if fault == "native_text" else 3]["content"] = "Invented replacement"
    else:
        path = directory / "private-process-graph.json"
        data = json.loads(path.read_bytes())
        if fault == "cost":
            data["selected_origins"][0]["completion_tokens"] += 1
        elif fault == "selected_origin":
            data["selected_origins"][0]["request_index"] = 0
        else:
            data["windows"][0]["selected"] = "branch-1-w0"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"Graph|graph|Selected"):
        audit_module.audit_process_graph_generation(
            s.config,
            s.settings,
            s.task,
            "Original public policy",
            s.policies,
            s.hint,
            directory,
            s.tokenizer,
            s.tokenizer,
        )
