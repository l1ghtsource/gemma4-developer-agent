import asyncio
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from gemma4_agent.task_curation.contracts import Repair, Verdict, save
from gemma4_agent.trajectories.contracts import CollectionConfig
from gemma4_agent.trajectories.provider import ProviderCapture, teacher_client
from gemma4_agent.trajectories.teacher_protocol import teacher_options, teacher_request_tokens


def wire_schema(kind: str) -> dict[str, Any]:
    schema = (Verdict if kind == "judge" else Repair).model_json_schema()

    def strip(value: Any) -> None:
        if isinstance(value, dict):
            # Installed grammar length restrictions do not safely handle JSON escapes.
            value.pop("minLength", None)
            value.pop("maxLength", None)
            for child in value.values():
                strip(child)
        elif isinstance(value, list):
            for child in value:
                strip(child)

    strip(schema)
    return schema


def messages(
    kind: str,
    original: dict[str, Any],
    candidate: dict[str, Any],
    policy: str,
    *,
    verdict: dict[str, Any] | None = None,
    test_files: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    payload = {
        "repository": original["repo"],
        "base_commit": original["base_commit"],
        "original_issue": original["problem_statement"],
        "candidate_issue": candidate["problem_statement"],
        "production_patch": original["patch"],
        "candidate_test_patch": candidate["test_patch"],
        "original_test_patch": original["test_patch"],
        "output_schema": wire_schema(kind),
    }
    if test_files is not None:
        payload["current_post_patch_test_files"] = test_files
    if kind == "repair":
        payload["judge_verdict"] = verdict
    return [
        {"role": "system", "content": policy},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


@lru_cache(maxsize=2)
def tokenizer_for(path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def request_body(
    config: CollectionConfig, request: list[dict[str, str]], kind: str
) -> dict[str, Any]:
    return {
        "model": config.model,
        "messages": request,
        "temperature": 0.1,
        "max_tokens": config.planner_output_tokens,
        "stream": False,
        **teacher_options(config, config.planner_reasoning_effort),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "task_curation_" + kind,
                "strict": True,
                "schema": wire_schema(kind),
            },
        },
    }


async def call(
    config: CollectionConfig,
    directory: Path,
    request: list[dict[str, str]],
    kind: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    count_tokens: Any = None,
) -> str:
    directory.mkdir(parents=True, exist_ok=False)
    body = request_body(config, request, kind)
    count = (
        count_tokens(body)
        if count_tokens
        else teacher_request_tokens(config, tokenizer_for(str(config.teacher_tokenizer)), body)
    )
    save(directory / "request.json", body)
    save(directory / "context.json", {"estimated_prompt_tokens": count})
    if count + config.planner_output_tokens + 1024 > config.teacher_context_tokens:
        raise ValueError("Whole evidence exceeds context; no truncation is allowed")
    capture = ProviderCapture(directory)
    client = (
        teacher_client(capture, config)
        if transport is None
        else httpx.AsyncClient(
            transport=transport,
            event_hooks={"request": [capture.request], "response": [capture.response]},
        )
    )
    try:
        async with asyncio.timeout(1200), client:
            response = await client.post(config.endpoint + "/chat/completions", json=body)
            response.raise_for_status()
            payload = response.json()
    finally:
        save(directory / "usage.json", capture.summary())
    summary = capture.summary()
    choice = payload["choices"][0]
    if not summary["usage_complete"] or choice.get("finish_reason") != "stop":
        raise ValueError("Uncosted, unfinished or truncated response")
    usage = payload["usage"]
    if usage["completion_tokens"] > config.planner_output_tokens:
        raise ValueError("Provider output exceeded registered cap")
    text = choice["message"].get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty structured answer")
    (directory / "answer.txt").write_text(text)
    return text
