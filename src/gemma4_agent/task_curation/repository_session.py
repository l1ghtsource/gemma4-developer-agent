import json
from pathlib import Path
from typing import Any

from pydantic import Field

from gemma4_agent.task_curation import tool_requests
from gemma4_agent.task_curation.bounded_repairs import BoundedLineRepair, bounded_repair_schema
from gemma4_agent.task_curation.contracts import StrictRecord, identity, parse_object, save
from gemma4_agent.task_curation.failures import TechnicalFailure
from gemma4_agent.task_curation.repository import RepositoryView
from gemma4_agent.task_curation.repository_direct import (
    direct_dispatch,
    direct_initial,
    direct_tools,
)
from gemma4_agent.task_curation.repository_tools import dispatch, tools
from gemma4_agent.task_curation.simple_review import SimpleReview
from gemma4_agent.trajectories.contracts import CollectionConfig


class RepositoryLimits(StrictRecord):
    max_model_calls: int = Field(default=12, ge=1, le=32)
    max_tool_calls: int = Field(default=48, ge=1, le=128)


class ReviewBudgetExhausted(ValueError):
    pass


async def run_session(
    config: CollectionConfig,
    root: Path,
    stage: str,
    view: RepositoryView,
    initial: dict[str, Any],
    policy: str,
    required_reads: list[tuple[str, str]],
    limits: RepositoryLimits | None,
    *,
    repair_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    repair = repair_files is not None
    final_name = "submit_repair" if repair else "submit_review"
    schema = (
        bounded_repair_schema(
            {
                p: {"kind": "test", "path": p, "lines": text.splitlines(keepends=True)}
                for p, text in (repair_files or {}).items()
            }
        )
        if repair
        else SimpleReview.model_json_schema()
    )
    direct = limits is None
    available = direct_tools(final_name, schema) if direct else tools(final_name, schema)
    shared = (
        Path(__file__)
        .with_name("repository_direct.md" if direct else "repository_review.md")
        .read_text()
    )
    payload = {
        **initial,
        "view": view.label,
        "view_sha256": view.sha256,
        "required_reads": required_reads,
    }
    if limits is None:
        payload = direct_initial(view, payload, required_reads)
    else:
        payload["remaining_model_calls"] = limits.max_model_calls
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": policy + "\n" + shared},
        {
            "role": "user",
            "content": json.dumps(
                payload,
                ensure_ascii=False,
            ),
        },
    ]
    used_tools = 0
    identifiers: set[str] = set()
    result = None
    turn = 0
    try:
        while limits is None or turn < limits.max_model_calls:
            directory = root / f"{stage}-call-{turn:03d}"
            try:
                message = await tool_requests.call(config, directory, messages, available)
            except TechnicalFailure as exc:
                if exc.code == "context_overflow":
                    raise ReviewBudgetExhausted(
                        "Complete conversation exceeds context headroom"
                    ) from exc
                raise
            calls = message["tool_calls"]
            if any(call["id"] in identifiers for call in calls):
                raise TechnicalFailure("duplicate_tool_id", "Tool identifier reused across turns")
            identifiers.update(call["id"] for call in calls)
            messages.append(message)
            if limits is not None and used_tools + len(calls) > limits.max_tool_calls:
                raise ReviewBudgetExhausted("Registered repository tool budget exhausted")
            used_tools += len(calls)
            observations = []
            for action in calls:
                name = action["function"]["name"]
                try:
                    arguments = parse_object(action["function"]["arguments"])
                except ValueError as exc:
                    if name == final_name:
                        raise
                    observation = {
                        "ok": False,
                        "error": "invalid_tool_arguments",
                        "detail": str(exc),
                    }
                else:
                    if name == final_name:
                        if len(calls) != 1:
                            observation = {
                                "ok": False,
                                "error": "Submit the final result alone, after source reads",
                            }
                        else:
                            parsed = (
                                BoundedLineRepair.model_validate(arguments)
                                if repair
                                else SimpleReview.model_validate(arguments)
                            )
                            needed = required_reads + (
                                [("current", e.path) for e in parsed.test_edits]
                                if isinstance(parsed, BoundedLineRepair)
                                else []
                            )
                            unread = [(v, p) for v, p in needed if not view.fully_read(v, p)]
                            if unread:
                                observation = {
                                    "ok": False,
                                    "error": "Read complete required files before submitting",
                                    "unread": unread,
                                }
                            elif (
                                isinstance(parsed, SimpleReview)
                                and parsed.missing_context
                                and not view.searched
                            ):
                                observation = {
                                    "ok": False,
                                    "error": "Search the repository for missing evidence before declaring it unavailable",
                                }
                            else:
                                result = parsed.model_dump()
                                observation = {"ok": True, "submitted": True}
                    else:
                        observation = (
                            direct_dispatch(view, name, arguments)
                            if direct
                            else dispatch(view, name, arguments)
                        )
                observations.append(
                    {"tool_call_id": action["id"], "name": name, "result": observation}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": action["id"],
                        "content": json.dumps(observation, ensure_ascii=False),
                    }
                )
            save(directory / "tool-results.json", observations)
            if result is not None:
                return result
            turn += 1
        raise ReviewBudgetExhausted("Registered model-call budget exhausted before final review")
    finally:
        save(
            root / f"{stage}-session.json",
            {
                "view_sha256": view.sha256,
                "tool_calls": used_tools,
                "result": result,
                "transcript_sha256": identity(messages),
                "reads": [
                    {"version": v, "path": p, "ranges": ranges}
                    for (v, p), ranges in view.reads.items()
                ],
                "searched": view.searched,
            },
        )
        save(root / f"{stage}-transcript.json", messages)
