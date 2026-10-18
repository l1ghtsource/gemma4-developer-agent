import asyncio
import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.causal_retention import (
    BoundThoughtVerdict,
    CausalRetentionPlan,
    ThoughtVerdict,
    apply_causal_retention,
    thought_digest,
    thought_fields,
    thought_verdict_schema,
)
from gemma4_agent.trajectories.contracts import CollectionConfig, json_digest, write_json
from gemma4_agent.trajectories.provider import ProviderCapture

SELECTOR_TOKENS = 2048


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Causal retention JSON has a duplicate decoded key")
        result[key] = value
    return result


def _nonfinite(value: str) -> Any:
    raise ValueError("Causal retention JSON has a non-finite constant: " + value)


def _object(text: str, *, limit: int = 16384) -> dict[str, Any]:
    if len(text) > limit:
        raise ValueError("Causal retention JSON exceeds its input bound")
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
    if not isinstance(value, dict):
        raise ValueError("Causal retention JSON must be an object")
    return value


def _binding(task: dict[str, Any], original: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "task": {key: task[key] for key in ["instance_id", "repo", "base_commit"]},
        "issue_sha256": thought_digest(task["problem_statement"]),
        "source_messages_sha256": json_digest(original),
        "data_binding_not_origin_authentication": True,
    }


def causal_retention_request(
    config: CollectionConfig,
    task: dict[str, Any],
    original: list[dict[str, Any]],
    prior: list[BoundThoughtVerdict],
    index: int,
    *,
    source_policy: str,
    selector_policy: str,
) -> dict[str, Any]:
    """Withhold the pending action, private guidance and every future message from selection."""
    from gemma4_agent.trajectories.natural import public_prefix

    if not source_policy.strip() or not selector_policy.strip():
        raise ValueError("Causal retention requires both registered policies")
    if original[:2] != public_prefix(task, source_policy):
        raise ValueError("Causal retention original public issue or policy changed")
    fields = dict(thought_fields(original))
    if type(index) is not int or index not in fields:
        raise ValueError("Causal retention target is not an original thinking field")
    plan = CausalRetentionPlan(
        schema_version="causal_whole_thought_retention_v1",
        source_messages_sha256=json_digest(original),
        decisions=prior,
    )
    earlier, _ = apply_causal_retention(original, plan, before_message=index)
    payload = {
        "original_issue": task["problem_statement"],
        "earlier_public_prefix": earlier,
        "target_original_thinking": {
            "message_index": index,
            "original_utf8_sha256": thought_digest(fields[index]),
            "numbered_lines": [
                {"line_index": line, "text": text}
                for line, text in enumerate(fields[index].splitlines(keepends=True))
            ],
        },
    }
    return {
        "model": config.model,
        "messages": [
            {"role": "system", "content": selector_policy},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "max_tokens": SELECTOR_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "causal_whole_thought_v1",
                "strict": True,
                "schema": thought_verdict_schema(fields[index]),
            },
        },
    }


def _choice(index: int, text: str, answer: str) -> BoundThoughtVerdict:
    verdict = ThoughtVerdict.model_validate(_object(answer))
    quote = ""
    if verdict.decision == "omit":
        lines = text.splitlines(keepends=True)
        index_in_field = verdict.original_line_index
        if (
            index_in_field is None
            or index_in_field >= len(lines)
            or not lines[index_in_field].strip()
        ):
            raise ValueError("Causal retention selected line is not original substantive text")
        quote = lines[index_in_field]
    return BoundThoughtVerdict(
        message_index=index,
        original_utf8_sha256=thought_digest(text),
        original_quote=quote,
        verdict=verdict,
    )


def audit_causal_retention(
    config: CollectionConfig,
    task: dict[str, Any],
    original: list[dict[str, Any]],
    directory: Path,
    *,
    source_policy: str,
    selector_policy: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bind the fixed projection to every actual costed causal request, without new inference."""
    if _object((directory / "source-binding.json").read_bytes().decode()) != _binding(
        task, original
    ):
        raise ValueError("Causal retention task or original source binding changed")
    fields = thought_fields(original)
    if not fields or {p.name for p in directory.glob("field-*")} != {
        f"field-{index}" for index, _ in fields
    }:
        raise ValueError("Causal retention field coverage differs from the original source")
    choices = []
    for index, text in fields:
        stage = directory / f"field-{index}"
        request = causal_retention_request(
            config,
            task,
            original,
            choices,
            index,
            source_policy=source_policy,
            selector_policy=selector_policy,
        )
        if (
            _object((stage / "effective_request.json").read_bytes().decode(), limit=2_000_000)
            != request
        ):
            raise ValueError("Causal retention request or earlier projection changed")
        usage = _object((stage / "usage.json").read_bytes().decode(), limit=65536)
        check_provider_lineage(stage, usage)
        with gzip.open(stage / "provider.jsonl.gz", "rt") as f:
            calls = list(map(json.loads, f))
        if len(calls) != 1 or calls[0]["request"] != request:
            raise ValueError("Causal retention requires one exact request per original field")
        response = calls[0]["response"].get("choices", [])
        if len(response) != 1 or response[0].get("finish_reason") != "stop":
            raise ValueError("Causal retention response was not completed")
        answer = response[0].get("message", {}).get("content")
        if not isinstance(answer, str) or (stage / "answer.txt").read_bytes().decode() != answer:
            raise ValueError("Causal retention original provider answer changed")
        choice = _choice(index, text, answer)
        if _object((stage / "decision.json").read_bytes().decode()) != choice.model_dump():
            raise ValueError("Causal retention original decision changed")
        choices.append(choice)
    expected = CausalRetentionPlan(
        schema_version="causal_whole_thought_retention_v1",
        source_messages_sha256=json_digest(original),
        decisions=choices,
    )
    saved = CausalRetentionPlan.model_validate(
        _object((directory / "plan.json").read_bytes().decode(), limit=1_048_576)
    )
    if saved != expected:
        raise ValueError("Causal retention plan changed")
    projected, manifest = apply_causal_retention(original, expected)
    if (
        _object((directory / "retention-manifest.json").read_bytes().decode(), limit=1_048_576)
        != manifest
    ):
        raise ValueError("Causal retention projection manifest changed")
    return projected, manifest


async def select_causal_retention(
    config: CollectionConfig,
    task: dict[str, Any],
    original: list[dict[str, Any]],
    directory: Path,
    *,
    source_policy: str,
    selector_policy: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select each whole field once, before quality feedback, retaining every failure and cost."""
    from transformers import AutoTokenizer

    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "source-binding.json", _binding(task, original))
    choices: list[BoundThoughtVerdict] = []
    complete = False
    try:
        fields = thought_fields(original)
        if not fields or config.teacher_tokenizer is None:
            raise ValueError("Causal retention requires original thinking and a pinned tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(config.teacher_tokenizer, local_files_only=True)
        if tokenizer is None:
            raise ValueError("Causal retention teacher tokenizer is unavailable")
        async with asyncio.timeout(1800):
            for index, text in fields:
                request = causal_retention_request(
                    config,
                    task,
                    original,
                    choices,
                    index,
                    source_policy=source_policy,
                    selector_policy=selector_policy,
                )
                stage = directory / f"field-{index}"
                stage.mkdir()
                encoded = tokenizer.apply_chat_template(
                    request["messages"],
                    tokenize=True,
                    add_generation_prompt=True,
                    reasoning_effort="low",
                )
                if isinstance(encoded, Mapping):
                    encoded = encoded["input_ids"]
                if len(encoded) + SELECTOR_TOKENS + 1024 > config.teacher_context_tokens:
                    raise ValueError(
                        "Complete causal retention context exceeds limit; no evidence dropped"
                    )
                write_json(stage / "effective_request.json", request)
                capture = ProviderCapture(stage)
                try:
                    async with asyncio.timeout(120), capture.client() as client:
                        response = await client.post(
                            config.endpoint + "/chat/completions", json=request
                        )
                        response.raise_for_status()
                        payload = response.json()
                    responses = payload.get("choices", [])
                    if len(responses) != 1:
                        raise ValueError("Causal retention response is not one original choice")
                    answer = responses[0].get("message", {}).get("content")
                    if isinstance(answer, str):
                        (stage / "answer.txt").write_bytes(answer.encode())
                    if not capture.summary()["usage_complete"]:
                        raise ValueError("Causal retention provider usage is incomplete")
                    if responses[0].get("finish_reason") != "stop" or not isinstance(answer, str):
                        raise ValueError("Causal retention response was not completed")
                    choice = _choice(index, text, answer)
                    write_json(stage / "decision.json", choice.model_dump())
                    choices.append(choice)
                finally:
                    write_json(stage / "usage.json", capture.summary())
        plan = CausalRetentionPlan(
            schema_version="causal_whole_thought_retention_v1",
            source_messages_sha256=json_digest(original),
            decisions=choices,
        )
        _, manifest = apply_causal_retention(original, plan)
        write_json(directory / "plan.json", plan.model_dump())
        write_json(directory / "retention-manifest.json", manifest)
        result = audit_causal_retention(
            config,
            task,
            original,
            directory,
            source_policy=source_policy,
            selector_policy=selector_policy,
        )
        complete = True
        return result
    finally:
        write_json(
            directory / "status.json",
            {
                "complete": complete,
                "completed_fields": [c.message_index for c in choices],
                "training_qualified": False,
            },
        )
