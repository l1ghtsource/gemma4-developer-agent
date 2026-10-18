import gzip
import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, json_digest
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_observation_claims,
    check_pending_budget,
    check_trajectory_reasoning,
    normalize_response,
    public_prefix,
    require_terminal_path,
)
from gemma4_agent.trajectories.process_graph import (
    ACTOR_FACTORY_LIMIT,
    PRIVATE_FACTORY_LIMIT,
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
from gemma4_agent.trajectories.process_graph_rollout import assessment_payload, check_graph_context
from gemma4_agent.trajectories.teaching_handoff_rollout import require_handoff_budgets
from gemma4_agent.trajectories.teaching_hints import ReferenceSolutionHint


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _lines(path: Path) -> list[dict[str, Any]]:
    return list(map(json.loads, path.read_text().splitlines())) if path.exists() else []


def _path_origins(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [*record["inherited_origins"], *record["steps"]]


def _node_goal(graph: ProcessGraph, established: dict[str, int]) -> str:
    available = frontier(graph, established)
    return (
        available[0].goal
        if available
        else "Review the observed fix and checks, then submit the production patch."
    )


def audit_process_graph_generation(
    config: CollectionConfig,
    settings: NaturalSettings,
    task: dict[str, Any],
    policy: str,
    policies: dict[str, str],
    hint: ReferenceSolutionHint,
    directory: Path,
    tokenizer: Any,
    teacher_tokenizer: Any,
) -> dict[str, Any]:
    """Recompute all factory requests and selected ancestry; consistency is not authentication."""
    require_handoff_budgets(config)
    manifest = _read(directory / "private-process-graph.json")
    public_task = {k: task[k] for k in ("instance_id", "repo", "base_commit", "problem_statement")}
    if (
        manifest["schema"] != "process_graph_realization_v2"
        or manifest["public_task"] != public_task
        or manifest["public_policy"] != policy
        or manifest["private_policies"] != policies
        or manifest["private_reference"] != hint.model_dump()
        or manifest["accepted"] is not False
        or manifest["training_qualified"] is not False
        or manifest["no_sft_export"] is not True
        or manifest["no_later_promotion"] is not True
    ):
        raise ValueError("Graph source task, policies, reference or quarantine changed")
    summary = _read(directory / "solve.json")
    if summary["error"] or not summary["submitted"]:
        raise ValueError("Graph source is partial or failed")
    check_provider_lineage(directory, summary["provider"])
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = list(map(json.loads, stream))
    events = manifest["model_events"]
    if len(calls) != len(events) or [e["request_index"] for e in events] != list(range(len(calls))):
        raise ValueError("Graph phase ledger differs from actual provider requests")
    identifiers = [c["response"].get("id") for c in calls]
    if any(not isinstance(i, str) or not i for i in identifiers) or len(set(identifiers)) != len(
        identifiers
    ):
        raise ValueError("Graph provider response IDs are missing or repeated")
    graph = private_answer(calls[manifest["graph_request_index"]]["response"], ProcessGraph)
    if graph.model_dump() != manifest["graph"]:
        raise ValueError("Graph differs from the original planner response")
    if not private_answer(
        calls[manifest["critique_request_index"]]["response"], GraphCritique
    ).approved:
        raise ValueError("Graph lacks an original approving critique")
    tools = _read(directory / "declared-tools.json")
    if tools != manifest["public_tools"]:
        raise ValueError("Graph SDK declarations changed")
    records = {row["id"]: row for row in manifest["branches"]}
    if len(records) != len(manifest["branches"]):
        raise ValueError("Graph segment IDs repeat")
    messages = {
        r["branch"]: _read(directory / r["branch"] / "messages.json") for r in records.values()
    }
    sdk = {name: _lines(directory / name / "tools.jsonl") for name in messages}
    _audit_ancestry(records, messages, sdk, public_task, policy)
    actor = private = 0
    rejected_response_indices = []
    for event, call in zip(events, calls, strict=True):
        request, response = call["request"], call["response"]
        used = response["usage"]["completion_tokens"]
        if type(used) is not int or used < 0 or used > request["max_tokens"]:
            raise ValueError("Graph call exceeded its actual completion ceiling")
        kind = event["kind"]
        if kind == "actor":
            expected = _actor_request(
                config, settings, event, records, messages, calls, graph, manifest, tools, actor
            )
            actor += used
        else:
            payload = _private_payload(
                kind, event, public_task, hint, graph, records, messages, manifest
            )
            expected = private_graph_request(
                config, policies[kind], kind, payload, PRIVATE_FACTORY_LIMIT - private
            )
            if event["context"]["payload_sha256"] != json_digest(payload):
                raise ValueError("Private graph request payload changed")
            private += used
        if expected != request:
            raise ValueError("Graph actual request differs from its causal phase builder")
        check_graph_context(config, request, teacher_tokenizer)
        try:
            response_usage(response)
        except ValueError:
            rejected_response_indices.append(call["index"])
        if actor > ACTOR_FACTORY_LIMIT or private > PRIVATE_FACTORY_LIMIT:
            raise ValueError("Graph actual factory completion cap exceeded")
    _audit_steps(records, messages, calls, sdk, tools, settings)
    established: dict[str, int] = {}
    stalled = 0
    for window in manifest["windows"]:
        if window["established_before"] != established:
            raise ValueError("Graph window changed selected prerequisite state")
        candidates = [records[i] for i in window["candidates"]]
        for candidate in candidates:
            if "assessment" not in candidate:
                if candidate["error"] is None:
                    raise ValueError("Unassessed candidate has no retained failure")
                continue
            answer = private_answer(
                calls[candidate["assessment_request_index"]]["response"], WindowAssessment
            )
            public = messages[candidate["branch"]][: candidate["end"]]
            measured = assess_window(graph, established, public, candidate["start"], answer)
            if measured != candidate["assessment"] or candidate["new_completion_tokens"] != sum(
                calls[r["request_index"]]["response"]["usage"]["completion_tokens"]
                for r in candidate["steps"]
            ):
                raise ValueError("Graph candidate assessment/cost changed")
        selected = select_window(candidates, stalled)
        if selected != window["selected"]:
            raise ValueError("Graph changed shortest-above-progress selection")
        measured = records[selected]["assessment"]
        established = measured["established"]
        stalled = 0 if measured["progress"] else stalled + 1
    selected = records[manifest["windows"][-1]["selected"]]
    public = messages[selected["branch"]]
    origins = _path_origins(selected)
    if public != _read(directory / "messages.json") or origins != manifest["selected_origins"]:
        raise ValueError("Selected graph path differs from its actual original branch")
    if (
        manifest["selected_branch"] != selected["branch"]
        or not (directory / "patch.diff").read_bytes().strip()
        or (directory / "patch.diff").read_bytes()
        != (directory / selected["branch"] / "patch.diff").read_bytes()
    ):
        raise ValueError("Selected graph patch differs from its actual submitted branch")
    if established.keys() != {n.id for n in graph.nodes}:
        raise ValueError("Selected graph path omitted observed milestones")
    require_terminal_path(public)
    seconds = sum(r.get("tool_wall_s", 0.0) for r in origins)
    used = sum(calls[r["request_index"]]["response"]["usage"]["completion_tokens"] for r in origins)
    if (
        used > 8192
        or summary["tool_wall_s"] != seconds
        or summary["selected_completion_tokens"] != used
        or summary["actor_factory_completion_tokens"] != actor
        or summary["private_factory_completion_tokens"] != private
    ):
        raise ValueError("Graph selected/factory completion or tool cost changed")
    selected_sdk = [sdk[r["branch"]][r["tool_row_index"]] for r in origins if "tool_row_index" in r]
    if selected_sdk != _lines(directory / "tools.jsonl"):
        raise ValueError("Selected SDK projection changed original execution rows")
    index = 2
    elapsed = 0.0
    for origin in origins:
        check_observation_claims(public[:index], public[index])
        if settings.protect_documented_options:
            from gemma4_agent.trajectories.retention import check_table_retention

            check_table_retention(task["problem_statement"], public[index])
        check_pending_budget(tokenizer, public[:index], public[index], tools, config, elapsed)
        elapsed += origin.get("tool_wall_s", 0.0)
        index += 2 if "tool_row_index" in origin else 1
    thinking = check_trajectory_reasoning(tokenizer, public, settings)
    return {
        "method": "process_graph_realization_v2",
        "complete": True,
        "actual_requests": len(calls),
        "selected_completion_tokens": used,
        "all_actor_completion_tokens": actor,
        "private_completion_tokens": private,
        "reasoning_included_in_completion": True,
        "original_native_reasoning_tokens": thinking,
        "private_target_goals_declared": True,
        "rejected_response_indices": rejected_response_indices,
        "all_branches_and_exact_replay_audited": True,
        "selected_original_pairs_and_sdk_rows_retained": True,
        "consistency_is_not_origin_authentication_or_semantic_truth": True,
        "accepted": False,
        "training_qualified": False,
    }


def _audit_ancestry(
    records: dict[str, Any],
    messages: dict[str, Any],
    sdk: dict[str, Any],
    task: dict[str, Any],
    policy: str,
) -> None:
    observed = set()
    for record in records.values():
        prefix = messages[record["branch"]][: record["start"]]
        parent = record["parent"]
        if parent is None:
            expected, origins = public_prefix(task, policy), []
        else:
            if parent not in observed:
                raise ValueError("Graph ancestry references a future or missing parent")
            previous = records[parent]
            expected = messages[previous["branch"]][: previous["end"]]
            origins = _path_origins(previous)
        if (
            prefix != expected
            or json_digest(prefix) != record["prefix_sha256"]
            or record["inherited_origins"] != origins
        ):
            raise ValueError("Graph branch did not start from the actual selected public prefix")
        if not record.get("continued_live_context"):
            actual = sdk[record["branch"]]
            prefix_calls = [
                (i, m["tool_calls"][0]) for i, m in enumerate(prefix) if m.get("tool_calls")
            ]
            for index, replay in enumerate(record["replay"]):
                i, call = prefix_calls[index]
                row = actual[index]
                _sdk_call(row, call)
                matches = json.dumps(row["result"], ensure_ascii=False) == prefix[i + 1]["content"]
                if replay != {
                    "tool_call_id": call["id"],
                    "matches": matches,
                    "actual_result_sha256": json_digest(row["result"]),
                }:
                    raise ValueError("Graph replay receipt differs from actual SDK result")
            if (
                len(record["replay"]) != len(prefix_calls)
                or any(not r["matches"] for r in record["replay"])
            ) and (record["error"] is None or record["steps"]):
                raise ValueError("Graph used a mismatched or incomplete replay prefix")
        observed.add(record["id"])


def _actor_request(
    config: CollectionConfig,
    settings: NaturalSettings,
    event: dict[str, Any],
    records: dict[str, Any],
    messages: dict[str, Any],
    calls: list[dict[str, Any]],
    graph: ProcessGraph,
    manifest: dict[str, Any],
    tools: list[dict[str, Any]],
    used: int,
) -> dict[str, Any]:
    meta = event["context"]
    segment = records[meta["segment"]]
    if event["branch"] != segment["branch"]:
        raise ValueError("Graph actor event changed context branch")
    prefix = messages[event["branch"]][: meta["message_index"]]
    if json_digest(prefix) != meta["public_prefix_sha256"]:
        raise ValueError("Graph actor actual public prefix changed")
    final = prefix[-1].get("name") == "submit_patch" and prefix[-1]["role"] == "tool"
    previous = manifest["windows"][segment["window"]]["established_before"]
    goal = (
        _node_goal(graph, previous)
        if segment["mode"] == "goal" and meta["message_index"] == segment["start"] and not final
        else None
    )
    if meta["goal"] != goal:
        raise ValueError("Graph actor received an unregistered/private feedback goal")
    count = sum(m["role"] == "assistant" for m in prefix)
    origins = _path_origins(segment)[:count]
    selected = sum(
        calls[r["request_index"]]["response"]["usage"]["completion_tokens"] for r in origins
    )
    return graph_actor_request(
        config,
        settings,
        prefix,
        tools,
        goal=goal,
        final=final,
        selected_used=selected,
        factory_remaining=ACTOR_FACTORY_LIMIT - used,
    )


def _private_payload(
    kind: str,
    event: dict[str, Any],
    task: dict[str, Any],
    hint: ReferenceSolutionHint,
    graph: ProcessGraph,
    records: dict[str, Any],
    messages: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    payload = {"public_task": task, "private_production_reference": hint.production_reference}
    if kind == "graph":
        return payload
    if kind == "critique":
        return {**payload, "proposed_graph": graph.model_dump()}
    if kind != "assessment":
        raise ValueError("Unknown graph private request phase")
    segment = records[event["branch"]]
    return assessment_payload(
        graph,
        manifest["windows"][segment["window"]]["established_before"],
        messages[segment["branch"]][: segment["end"]],
        segment["start"],
    )


def _sdk_call(row: dict[str, Any], call: dict[str, Any]) -> None:
    function = call["function"]
    if (
        row["tool"] != function["name"]
        or row["arguments"] != json.loads(function["arguments"])
        or row["positional"]
    ):
        raise ValueError("Graph SDK row differs from its actual original actor call")


def _audit_steps(
    records: dict[str, Any],
    messages: dict[str, Any],
    calls: list[dict[str, Any]],
    sdk: dict[str, Any],
    tools: list[dict[str, Any]],
    settings: NaturalSettings,
) -> None:
    attributed = {name: set() for name in sdk}
    for record in records.values():
        if not record.get("continued_live_context"):
            attributed[record["branch"]].update(range(len(record["replay"])))
        index = record["start"]
        public = messages[record["branch"]]
        for origin in record["steps"]:
            call = calls[origin["request_index"]]
            final = public[index - 1].get("name") == "submit_patch"
            expected = normalize_response(
                call["response"],
                {t["function"]["name"] for t in tools},
                final=final,
                minimum_reasoning=settings.minimum_reasoning_characters,
            )
            if (
                public[index] != expected
                or origin["completion_tokens"] != call["response"]["usage"]["completion_tokens"]
                or origin["branch"] != record["branch"]
                or origin["segment"] != record["id"]
            ):
                raise ValueError(
                    "Graph retained response differs from the original provider object"
                )
            if "tool_row_index" in origin:
                row = sdk[record["branch"]][origin["tool_row_index"]]
                _sdk_call(row, expected["tool_calls"][0])
                observation = {
                    "role": "tool",
                    "name": row["tool"],
                    "tool_call_id": expected["tool_calls"][0]["id"],
                    "content": json.dumps(row["result"], ensure_ascii=False),
                }
                if public[index + 1] != observation or row["wall_s"] != origin["tool_wall_s"]:
                    raise ValueError(
                        "Graph retained observation or cost differs from actual execution"
                    )
                attributed[record["branch"]].add(origin["tool_row_index"])
                index += 2
            else:
                index += 1
    if any(attributed[name] != set(range(len(rows))) for name, rows in sdk.items()):
        raise ValueError("Graph SDK journal has unattributed or missing replay/action rows")
