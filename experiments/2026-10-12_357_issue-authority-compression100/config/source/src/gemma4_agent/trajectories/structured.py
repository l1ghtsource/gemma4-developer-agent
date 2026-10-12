import gzip
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from unidiff import PatchSet

from gemma4_agent.trajectories.contracts import CollectionConfig


def stage_response_format(
    config: CollectionConfig, messages: list[dict[str, str]]
) -> dict[str, Any]:
    """Constrain stage JSON to the actual schema and source ranges without changing evidence."""
    if config.structured_output == "json_object":
        return {"type": "json_object"}
    payload = json.loads(messages[-1]["content"])
    schema = deepcopy(payload["output_schema"])
    definitions = schema.get("$defs", {})
    if "production_patch" in payload and "RequirementSelection" in definitions:
        paths = sorted(file.path for file in PatchSet(payload["production_patch"]))
        if not paths:
            raise ValueError("Eligibility schema requires nonempty production paths")
        properties = definitions["RequirementSelection"]["properties"]
        properties["patch_paths"]["items"] = {"type": "string", "enum": paths}
        source_lines = definitions["SourceLines"]
        properties["issue_lines"] = bounded_lines(
            source_lines, len(payload["original_issue"].splitlines())
        )
        rejection = definitions["RejectionSelection"]
        variants = []
        for source in ["original_issue", "production_patch"]:
            variant = deepcopy(rejection)
            variant["properties"]["source"] = {"type": "string", "const": source}
            variant["properties"]["source_lines"] = bounded_lines(
                source_lines, len(payload[source].splitlines())
            )
            variants.append(variant)
        definitions["RejectionSelection"] = {"anyOf": variants}
    if "RetainedAction" in definitions:
        ledger = payload["successful_rollout"]["executed_tools"]
        maximum = len(ledger) - 1
        if maximum < 0:
            raise ValueError("Compression schema requires a real nonempty ledger")
        for name in ["RetainedAction", "OmittedAction"]:
            definitions[name]["properties"]["source_index"]["maximum"] = maximum
        definitions["RetainedAction"]["properties"]["analysis"]["maxLength"] = 0
        schema["properties"]["final"]["maxLength"] = 0
        schema["properties"]["retained_actions"]["maxItems"] = min(
            config.student.tool_calls, config.student.turns, 60
        )
        schema["properties"]["omissions"]["maxItems"] = len(ledger)
        coverage = definitions["SelectedCoverage"]["properties"]
        coverage["source_indices"]["items"]["maximum"] = maximum
        identifiers = [row["identifier"] for row in payload["requirements"]]
        if identifiers:
            coverage["identifier"] = {"type": "string", "enum": identifiers}
    elif "OmittedAction" in definitions and payload.get("selection_encoding") == "omissions_only":
        maximum = len(payload["successful_rollout"]["executed_tools"]) - 1
        if maximum < 0:
            raise ValueError("Compression schema requires a real nonempty ledger")
        required = set(payload["essential_source_indices"])
        optional = [i for i in range(maximum + 1) if i not in required]
        definitions["OmittedAction"]["properties"]["source_index"] = {
            "type": "integer",
            "enum": optional or list(range(maximum + 1)),
        }
        schema["properties"]["omissions"]["maxItems"] = len(optional)
        coverage = definitions["SelectedCoverage"]["properties"]
        coverage["source_indices"]["items"]["maximum"] = maximum
        identifiers = [row["identifier"] for row in payload["requirements"]]
        if identifiers:
            coverage["identifier"] = {"type": "string", "enum": identifiers}
    if "RequirementEvidence" in definitions:
        evidence = definitions["RequirementEvidence"]["properties"]
        identifiers = [row["identifier"] for row in payload["requirements"]]
        if identifiers:
            evidence["identifier"] = {"type": "string", "enum": identifiers}
        steps = payload["preservation_map"]["steps"]
        checks = [i for i, step in enumerate(steps) if step["tool_name"] == "run_command"]
        if not checks:
            raise ValueError("Requirement evidence needs an actual executed command")
        evidence["final_check_step"] = {"type": "integer", "enum": checks}
        if config.review_quote_encoding == "schema_enum":
            if config.review_observation_line_index:
                catalog = payload["actual_replay_check_lines"]
                evidence["command_excerpt"] = {
                    "type": "string",
                    "enum": [f"step_index:{i}" for i in checks],
                }
                line_indices = sorted(
                    {line["line_index"] for row in catalog for line in row["observed_lines"]}
                )
                if not line_indices:
                    raise ValueError("Indexed evidence schema requires actual nonblank output")
                evidence["observed_excerpt"] = {
                    "type": "string",
                    "enum": [f"line_index:{i}" for i in line_indices],
                }
            variants = []
            for requirement in payload["requirements"]:
                variant = deepcopy(definitions["RequirementEvidence"])
                variant["properties"]["identifier"] = {
                    "type": "string",
                    "const": requirement["identifier"],
                }
                variant["properties"]["issue_quote"] = {
                    "type": "string",
                    "const": requirement["quote"],
                }
                variants.append(variant)
            if not variants:
                raise ValueError("Enumerated requirement evidence requires frozen requirements")
            definitions["RequirementEvidence"] = {"anyOf": variants}
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.get("title", "trajectory_stage"), "schema": schema},
    }


def bounded_lines(schema: dict[str, Any], count: int) -> dict[str, Any]:
    """Limit citations to the actual immutable text; ordering still needs parser validation."""
    if count < 1:
        raise ValueError("Indexed citations require nonempty original source")
    bounded = deepcopy(schema)
    for key in ["first_line", "last_line"]:
        bounded["properties"][key]["maximum"] = count
    return bounded


def check_structured_request(directory: Path, config: CollectionConfig) -> None:
    """Recompute the exact wire schema from frozen config and effective stage evidence."""
    if config.structured_output != "json_schema":
        return
    messages = json.loads((directory / "effective_request.json").read_text())
    expected = stage_response_format(config, messages)
    with gzip.open(directory / "requests.jsonl.gz", "rt") as stream:
        requests = [json.loads(line)["request"] for line in stream]
    if not requests or any(
        row.get("messages") != messages or row.get("response_format") != expected
        for row in requests
    ):
        raise ValueError("Stage wire schema or effective messages differ from frozen inputs")


def check_structured_answer_lineage(directory: Path) -> None:
    """Bind a saved structured answer to the actual single provider response content."""
    with gzip.open(directory / "provider.jsonl.gz", "rt") as stream:
        responses = [json.loads(line)["response"] for line in stream]
    if len(responses) != 1:
        raise ValueError("Structured stage lacks exactly one actual provider response")
    try:
        content = responses[0]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Structured provider response has no answer content") from error
    if not isinstance(content, str) or (directory / "answer.txt").read_bytes() != content.encode(
        "utf-8"
    ):
        raise ValueError("Saved structured answer differs from actual provider content")
