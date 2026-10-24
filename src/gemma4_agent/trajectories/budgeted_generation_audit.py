import gzip
import json
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.budgeted_completion import (
    public_completion_state,
    require_phase_response,
)
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.natural import (
    NaturalSettings,
    check_observation_claims,
    normalize_response,
    public_prefix,
    remaining_source_completion,
    require_completion_profile,
    source_generation_request,
)


def audit_budgeted_generation(
    directory: Path,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    policy: str,
    task: dict[str, Any],
    settings: NaturalSettings,
    config: CollectionConfig,
    *,
    complete: bool,
) -> dict[str, Any]:
    """Recompute all actual requests, including one failed/unanswered unretained last response."""
    if settings.completion_control != "budgeted_blind_v1":
        raise ValueError("Budgeted generation audit requires its explicit source profile")
    require_completion_profile(config, settings, 8192)
    if messages[:2] != public_prefix(task, policy):
        raise ValueError("Budgeted public issue/policy differs from registered inputs")
    journals = []
    for name in ("provider.jsonl.gz", "requests.jsonl.gz"):
        path = directory / name
        if path.exists():
            with gzip.open(path, "rt") as stream:
                journals.append([json.loads(line) for line in stream])
        else:
            journals.append([])
    responses, requests = journals
    if len(requests) not in {len(responses), len(responses) + (not complete)}:
        raise ValueError("Budgeted request/response journal count differs")
    calls = []
    for ordinal, row in enumerate(requests):
        if row["index"] != ordinal:
            raise ValueError("Budgeted request journal order differs")
        if ordinal < len(responses):
            call = responses[ordinal]
            if call["index"] != ordinal or call["request"] != row["request"]:
                raise ValueError("Budgeted response is bound to a different actual request")
        else:
            call = {"request": row["request"], "response": None, "status_code": None}
        calls.append(call)
    indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(calls) not in {len(indices), len(indices) + (not complete)}:
        raise ValueError("Budgeted generation omitted, duplicated or reordered provider calls")
    ledger_path = directory / "tools.jsonl"
    ledger = (
        [json.loads(line) for line in ledger_path.read_text().splitlines()]
        if ledger_path.exists()
        else []
    )
    observations = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    if len(ledger) != len(observations):
        raise ValueError("Budgeted generation SDK ledger differs from retained observations")
    for index, row in zip(observations, ledger, strict=True):
        call = messages[index - 1]["tool_calls"][0]
        observed = messages[index]
        if (
            observed.get("tool_call_id") != call["id"]
            or observed.get("name") != row["tool"]
            or row["tool"] != call["function"]["name"]
            or row["arguments"] != json.loads(call["function"]["arguments"])
            or row["result"] != json.loads(observed["content"])
        ):
            raise ValueError("Budgeted generation SDK action/result binding changed")
    names = {tool["function"]["name"] for tool in tools}
    rows = []
    for ordinal, call in enumerate(calls):
        retained = ordinal < len(indices)
        prefix = messages[: indices[ordinal]] if retained else messages
        if len(prefix) > 2 and prefix[-1]["role"] != "tool":
            raise ValueError("Budgeted request follows a final answer or an unexecuted action")
        _, final = public_completion_state(prefix)
        request, phase = source_generation_request(
            config,
            settings,
            prefix,
            tools,
            calls[:ordinal],
            final=final,
            source_completion_limit=8192,
        )
        if call["request"] != request or phase is None:
            raise ValueError(
                "Actual budgeted request differs from its complete public prefix/profile"
            )
        cost_error = response_error = None
        try:
            remaining_source_completion(calls[: ordinal + 1], 8192)
        except (ValueError, TypeError, KeyError) as exc:
            cost_error = str(exc)
        try:
            if call.get("status_code") != 200:
                raise ValueError("Original provider request is unanswered or non-success")
            response = call.get("response")
            if not isinstance(response, dict):
                raise ValueError("Original provider response is unanswered")
            actual = normalize_response(
                response,
                names,
                final=final,
                minimum_reasoning=settings.minimum_reasoning_characters,
            )
            require_phase_response(phase, actual)
            prior_ids = {c["id"] for m in prefix for c in m.get("tool_calls", [])}
            if any(c["id"] in prior_ids for c in actual.get("tool_calls", [])):
                raise ValueError("Model reused a tool identifier")
            check_observation_claims(prefix, actual)
            if retained and actual != messages[indices[ordinal]]:
                raise ValueError("Retained native reasoning/action differs from original response")
        except (ValueError, TypeError, KeyError) as exc:
            response_error = str(exc)
        if retained and (cost_error or response_error):
            raise ValueError(cost_error or response_error)
        rows.append(
            {
                "ordinal": ordinal,
                "phase": phase.name,
                "retained": retained,
                "status_code": call.get("status_code"),
                "cost_error": cost_error,
                "response_error": response_error,
            }
        )
    if complete and (
        not rows or rows[-1]["phase"] != "final" or messages[-1]["role"] != "assistant"
    ):
        raise ValueError("Complete budgeted path lacks its original post-submission final")
    return {
        "schema": "budgeted_blind_generation_audit_v1",
        "calls": rows,
        "complete": complete,
        "semantic_truth_certified": False,
    }
