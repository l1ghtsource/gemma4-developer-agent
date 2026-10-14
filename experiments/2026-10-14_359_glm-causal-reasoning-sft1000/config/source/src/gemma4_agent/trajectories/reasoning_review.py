import gzip
import json
import re
from pathlib import Path
from typing import Any

from gemma4_agent.trajectories.causal_reasoning import CausalPrefixVerdict, reasoning_review_config
from gemma4_agent.trajectories.contracts import CollectionConfig, write_json


def review_config(config: CollectionConfig, attempt: int) -> CollectionConfig:
    """Increase only the response allocation after a malformed or exhausted response."""
    critic = reasoning_review_config(config)
    tokens = (
        config.reasoning_review_tokens if attempt == 0 else config.reasoning_review_format_tokens
    )
    return critic.model_copy(
        update={"planner_output_tokens": tokens, "reasoning_output_tokens": tokens}
    )


def actual_answer(directory: Path) -> str:
    """Bind the stage text to its actual captured provider response, including empty answers."""
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        records = [json.loads(line) for line in stream]
    text = records[-1]["response"]["choices"][0]["message"].get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Stage has no completed costed answer")
    if text != (directory / "answer.txt").read_text():
        raise ValueError("Stored reasoning answer differs from actual provider response")
    return text


def review_directory(stage: Path, attempt: int) -> Path:
    return stage / ("reviewer" if attempt == 0 else f"reviewer-fallback-{attempt}")


def partial_rejection(text: str) -> bool:
    return bool(re.search(r'"decision"\s*:\s*"reject"', text[:200]))


def check_rejection_preserved(rows: list[dict[str, Any]], verdict: CausalPrefixVerdict) -> None:
    if verdict.decision == "accept" and any(row.get("partial_rejection") for row in rows[:-1]):
        raise ValueError("Format fallback acceptance conflicts with an earlier malformed rejection")


async def review_note(
    config: CollectionConfig, stage: Path, request: list[dict[str, str]]
) -> CausalPrefixVerdict:
    """Retry only unusable schema responses; a valid semantic rejection returns immediately."""
    from gemma4_agent.trajectories.provider import structured_call

    attempts: list[dict[str, Any]] = []
    for index in range(config.reasoning_review_format_attempts):
        directory = review_directory(stage, index)
        critic = review_config(config, index)
        row: dict[str, Any] = {"attempt": index, "response_tokens": critic.planner_output_tokens}
        attempts.append(row)
        text = ""
        try:
            text, _ = await structured_call(critic, directory, request)
            verdict = CausalPrefixVerdict.model_validate_json(text)
        except ValueError as exc:
            row.update(error=str(exc), partial_rejection=partial_rejection(text))
            write_json(
                stage / "reviewer-attempts.json", {"attempts": attempts, "selected_attempt": None}
            )
            usage = directory / "usage.json"
            if not usage.exists() or not json.loads(usage.read_text()).get("usage_complete"):
                raise
            continue
        row["parsed"] = True
        write_json(directory / "result.json", verdict.model_dump())
        write_json(
            stage / "reviewer-attempts.json", {"attempts": attempts, "selected_attempt": index}
        )
        check_rejection_preserved(attempts, verdict)
        return verdict
    raise ValueError("Reasoning critic exhausted format attempts: " + attempts[-1]["error"])


def audit_note_review(
    config: CollectionConfig, stage: Path, request: list[dict[str, str]]
) -> CausalPrefixVerdict:
    """Recompute every known-cost format failure and the exact selected provider verdict."""
    from gemma4_agent.trajectories.audit import check_provider_lineage
    from gemma4_agent.trajectories.causal_reasoning import check_reasoning_cap
    from gemma4_agent.trajectories.structured import check_structured_request

    manifest = json.loads((stage / "reviewer-attempts.json").read_text())
    rows = manifest["attempts"]
    if not rows or len(rows) > config.reasoning_review_format_attempts:
        raise ValueError("Reasoning critic format attempt count changed")
    for index, row in enumerate(rows):
        directory = review_directory(stage, index)
        critic = review_config(config, index)
        if row["attempt"] != index or row["response_tokens"] != critic.planner_output_tokens:
            raise ValueError("Reasoning critic format allocation changed")
        check_provider_lineage(directory, json.loads((directory / "usage.json").read_text()))
        check_structured_request(directory, critic)
        check_reasoning_cap(directory, critic)
        if request != json.loads((directory / "effective_request.json").read_text()):
            raise ValueError("Reasoning reviewer received future or changed context")
        text = ""
        try:
            text = actual_answer(directory)
            verdict = CausalPrefixVerdict.model_validate_json(text)
        except ValueError as exc:
            if (
                row.get("parsed")
                or row.get("error") != str(exc)
                or row.get("partial_rejection") != partial_rejection(text)
            ):
                raise ValueError("Reasoning critic format failure was rewritten") from exc
            continue
        if manifest["selected_attempt"] != index or index != len(rows) - 1 or not row.get("parsed"):
            raise ValueError("A valid semantic verdict was discarded for another critic attempt")
        if verdict.model_dump() != json.loads((directory / "result.json").read_text()):
            raise ValueError("Reasoning verdict changed from actual provider response")
        check_rejection_preserved(rows, verdict)
        return verdict
    raise ValueError("Reasoning critic exhausted format attempts: " + rows[-1]["error"])
