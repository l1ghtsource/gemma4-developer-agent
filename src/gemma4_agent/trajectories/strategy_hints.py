import asyncio
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.audit import check_provider_lineage
from gemma4_agent.trajectories.contracts import CollectionConfig, digest, json_digest, write_json
from gemma4_agent.trajectories.provider import ProviderCapture
from gemma4_agent.trajectories.teaching_hints import StrategyInstructionHint

STRATEGY_RESPONSE_TOKENS = 2048
STRATEGY_WORD = r"[A-Za-z0-9_.,;:/()'?!%+=#<>&-]+"
STRATEGY_INSTRUCTION_PATTERN = rf"^{STRATEGY_WORD}( {STRATEGY_WORD}){{0,119}}$"


def strategy_response_schema() -> dict[str, Any]:
    """Constrain this ASCII instruction profile; the runtime character bound stays separate."""
    return {
        "type": "object",
        "properties": {"instruction": {"type": "string", "pattern": STRATEGY_INSTRUCTION_PATTERN}},
        "required": ["instruction"],
        "additionalProperties": False,
    }


def strategy_request(
    config: CollectionConfig, task: dict[str, Any], patch: str, policy: str
) -> dict[str, Any]:
    """Expose only the registered issue/reference to the separate instruction producer."""
    from gemma4_agent.trajectories.verifier import production_patch

    production_patch(patch, set())
    if len(patch) > 65536:
        raise ValueError("Strategy reference exceeds the bounded production input")
    if not policy.strip():
        raise ValueError("Strategy instruction policy is empty")
    return {
        "model": config.model,
        "messages": [
            {"role": "system", "content": policy},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "original_issue": task["problem_statement"],
                        "private_production_reference": patch,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        "temperature": 0.1,
        "max_tokens": STRATEGY_RESPONSE_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "strategy_instruction_v2",
                "strict": True,
                "schema": strategy_response_schema(),
            },
        },
    }


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Strategy JSON contains a duplicate decoded key")
        result[name] = value
    return result


def _no_nonfinite(value: str) -> Any:
    raise ValueError("Strategy JSON contains a non-finite constant: " + value)


def strategy_hint_from_answer(
    task: dict[str, Any], patch: str, request: dict[str, Any], answer: str
) -> StrategyInstructionHint:
    """Decode one original JSON field without rewriting it; shape proves no semantic truth."""
    if len(answer) > 16384:
        raise ValueError("Strategy JSON response exceeds the bounded input size")
    try:
        payload = json.loads(answer, object_pairs_hook=_unique_fields, parse_constant=_no_nonfinite)
    except json.JSONDecodeError as exc:
        raise ValueError("Strategy answer must be one instruction JSON object") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != {"instruction"}
        or not isinstance(payload["instruction"], str)
    ):
        raise ValueError("Strategy answer must contain only one textual instruction field")
    instruction = payload["instruction"]
    if (
        not instruction
        or len(instruction) > 1400
        or len(instruction.split()) > 120
        or re.fullmatch(STRATEGY_INSTRUCTION_PATTERN, instruction) is None
    ):
        raise ValueError("Strategy instruction must be one bounded ASCII word paragraph")
    return StrategyInstructionHint(
        instance_id=task["instance_id"],
        repo=task["repo"],
        base_commit=task["base_commit"],
        issue_sha256=hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
        reference_patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),
        instruction=instruction,
        generator_request_sha256=json_digest(request),
        generator_answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
        instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
    )


def audit_strategy_hint(
    config: CollectionConfig,
    task: dict[str, Any],
    patch: str,
    directory: Path,
    policy: str,
) -> StrategyInstructionHint:
    """Bind one unchanged instruction to its real costed provider request and response."""
    import gzip

    request = strategy_request(config, task, patch, policy)
    if json.loads((directory / "effective_request.json").read_bytes()) != request:
        raise ValueError("Strategy producer request changed")
    summary = json.loads((directory / "usage.json").read_bytes())
    check_provider_lineage(directory, summary)
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        calls = list(map(json.loads, stream))
    if (
        len(calls) != 1
        or calls[0]["request"] != request
        or not 200 <= calls[0]["status_code"] < 300
    ):
        raise ValueError("Strategy guidance requires exactly one successful registered call")
    choices = calls[0]["response"].get("choices", [])
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise ValueError("Strategy instruction was not completed")
    answer = choices[0]["message"].get("content")
    if not isinstance(answer, str) or (directory / "answer.txt").read_text() != answer:
        raise ValueError("Strategy instruction differs from original provider text")
    hint = strategy_hint_from_answer(task, patch, request, answer)
    if (directory / "instruction.txt").read_text() != hint.instruction:
        raise ValueError("Strategy instruction differs from the original decoded JSON field")
    if json.loads((directory / "hint.json").read_bytes()) != hint.model_dump():
        raise ValueError("Strategy instruction task or answer binding changed")
    return hint


async def generate_strategy_hint(
    config: CollectionConfig,
    task: dict[str, Any],
    patch: str,
    directory: Path,
    policy: str,
) -> StrategyInstructionHint:
    """Generate once before solving; never feed critic/native feedback or repair an answer."""
    from transformers import AutoTokenizer

    directory.mkdir(parents=True, exist_ok=False)
    request = strategy_request(config, task, patch, policy)
    if config.teacher_tokenizer is None:
        raise ValueError("Pinned teacher tokenizer is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(config.teacher_tokenizer, local_files_only=True)
    if tokenizer is None:
        raise ValueError("Pinned teacher tokenizer is unavailable")
    encoded = tokenizer.apply_chat_template(
        request["messages"], tokenize=True, add_generation_prompt=True, reasoning_effort="low"
    )
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    if len(encoded) + STRATEGY_RESPONSE_TOKENS + 1024 > config.teacher_context_tokens:
        raise ValueError("Complete strategy input exceeds context; no source was dropped")
    write_json(directory / "effective_request.json", request)
    capture = ProviderCapture(directory)
    try:
        async with asyncio.timeout(120), capture.client() as client:
            response = await client.post(config.endpoint + "/chat/completions", json=request)
            response.raise_for_status()
            payload = response.json()
        summary = capture.summary()
        if not summary["usage_complete"]:
            raise ValueError("Strategy producer usage is incomplete")
        choices = payload.get("choices", [])
        if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
            raise ValueError("Strategy instruction was not completed")
        answer = choices[0]["message"].get("content")
        if not isinstance(answer, str):
            raise ValueError("Strategy producer has no textual instruction")
        (directory / "answer.txt").write_text(answer)
        hint = strategy_hint_from_answer(task, patch, request, answer)
        (directory / "instruction.txt").write_text(hint.instruction)
        write_json(directory / "hint.json", hint.model_dump())
    finally:
        write_json(directory / "usage.json", capture.summary())
    audited = audit_strategy_hint(config, task, patch, directory, policy)
    write_json(
        directory / "audit.json",
        {
            "hint_sha256": digest(directory / "hint.json"),
            "one_actual_generator_call": True,
            "private_context_removed_from_student": True,
            "semantics_or_student_benefit_proven": False,
            "training_qualified": False,
        },
    )
    return audited
