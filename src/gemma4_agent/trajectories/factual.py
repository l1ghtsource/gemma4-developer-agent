import ast
import json
import re
import textwrap
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from gemma4_agent.trajectories.contracts import CollectionConfig, StrictRecord, write_json
from gemma4_agent.trajectories.provider import structured_call


class FactualClaim(StrictRecord):
    message_index: int = Field(ge=2)
    claim_quote: str = Field(min_length=8)
    evidence_indices: list[int] = Field(min_length=1)
    kind: Literal["python_signature", "tool_exit", "pytest_summary", "same_failed_ids"]
    source_quote: str
    function_name: str
    expected_posonly: list[str]
    expected_regular: list[str]
    expected_kwonly: list[str]
    expected_exit_code: int | None
    expected_test_counts: dict[str, int]
    expected_failed_ids: list[str]


class FactualInventory(StrictRecord):
    claims: list[FactualClaim]
    unsupported_factual_quotes: list[str]
    extraction_notes: str


def public_strings(message: dict[str, Any]) -> list[str]:
    content = message.get("content", "")
    values = [content]
    if message["role"] == "tool":
        try:
            result = json.loads(content)
        except ValueError:
            return values

        def strings(value: Any) -> None:
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, dict):
                for item in value.values():
                    strings(item)
            elif isinstance(value, list):
                for item in value:
                    strings(item)

        strings(result)
    return values


def require_quote_fidelity(claim: FactualClaim) -> None:
    """Check explicit numbers/identities against model words before trusting compiled fields."""
    quote = claim.claim_quote
    if claim.kind == "tool_exit":
        stated = {
            int(value)
            for value in re.findall(
                r"\b(?:exit\s+(?:code|status)|return\s*code)\s*(?:(?:of|is|was)\s+)?[:=]?\s*(-?\d+)",
                quote,
                re.I,
            )
        }
        if stated and stated != {claim.expected_exit_code}:
            raise ValueError("Compiled exit code differs from the actual claim quote")
    elif claim.kind == "pytest_summary":
        stated_counts = {
            kind: int(count)
            for count, kind in re.findall(
                r"\b(\d+)\s+(?:tests?\s+)?(passed|failed|skipped|errors?|xfailed|xpassed)\b",
                quote,
                re.I,
            )
        }
        if any(claim.expected_test_counts.get(k) != v for k, v in stated_counts.items()):
            raise ValueError("Compiled test counts differ from the actual claim quote")
    elif claim.kind == "same_failed_ids":
        stated_ids = {
            match.rstrip(".") for match in re.findall(r"\b[\w./-]+\.py::[^\s,;\"'`]+", quote)
        }
        if stated_ids and stated_ids != set(claim.expected_failed_ids):
            raise ValueError("Compiled failed test identities differ from the actual claim quote")


def pytest_summary_counts(output: str) -> dict[str, int]:
    """Read the last visible pytest summary without guessing truncated results."""
    summaries = [line for line in output.splitlines() if re.search(r"\bin \d+(?:\.\d+)?s\b", line)]
    return {
        kind: int(count)
        for count, kind in re.findall(
            r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)",
            summaries[-1] if summaries else "",
        )
    }


def validate_fact(claim: FactualClaim, messages: list[dict[str, Any]]) -> dict[str, Any]:
    if claim.message_index >= len(messages):
        raise ValueError("Claim index is outside the real trajectory")
    model = messages[claim.message_index]
    if model["role"] != "assistant" or claim.claim_quote not in (
        model.get("reasoning_content", "") + "\n" + model.get("content", "")
    ):
        raise ValueError("Fact is not an exact actual model quote")
    if any(
        index < 1 or index >= claim.message_index or messages[index]["role"] not in {"user", "tool"}
        for index in claim.evidence_indices
    ):
        raise ValueError("Fact cites unavailable, future or assistant evidence")
    require_quote_fidelity(claim)
    evidence = [messages[index] for index in claim.evidence_indices]
    if claim.kind == "python_signature":
        if not claim.source_quote or not any(
            claim.source_quote in value for row in evidence for value in public_strings(row)
        ):
            raise ValueError("AST probe invented an unseen source fragment")
        source = textwrap.dedent(claim.source_quote).strip()
        if source.endswith(":"):
            source += "\n    pass"
        tree = ast.parse(source)
        functions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == claim.function_name
        ]
        if len(functions) != 1:
            raise ValueError("AST probe does not identify one actual function")
        args = functions[0].args
        actual = {
            "posonly": [arg.arg for arg in args.posonlyargs],
            "regular": [arg.arg for arg in args.args],
            "kwonly": [arg.arg for arg in args.kwonlyargs],
        }
        expected = {
            "posonly": claim.expected_posonly,
            "regular": claim.expected_regular,
            "kwonly": claim.expected_kwonly,
        }
        if actual != expected:
            raise ValueError("Actual Python AST contradicts the model claim: " + json.dumps(actual))
        return actual
    if any(row["role"] != "tool" for row in evidence):
        raise ValueError("Execution claims need real tool observations")
    results = [json.loads(row["content"]) for row in evidence]
    if claim.kind == "tool_exit":
        if (
            len(results) != 1
            or results[0].get("exit_code") != claim.expected_exit_code
            or claim.expected_exit_code is None
        ):
            raise ValueError("Model exit-code claim contradicts actual command")
        return {"exit_code": results[0]["exit_code"]}
    outputs = [str(row.get("stdout", "")) + "\n" + str(row.get("stderr", "")) for row in results]
    if claim.kind == "pytest_summary":
        if len(outputs) != 1 or not claim.expected_test_counts:
            raise ValueError("Test-count claim needs one complete command summary")
        counts = pytest_summary_counts(outputs[0])
        if not counts or counts != claim.expected_test_counts:
            raise ValueError(
                "Actual pytest summary contradicts or cannot support the stated counts"
            )
        return counts
    failed = [set(re.findall(r"(?m)^FAILED\s+(\S+)", output)) for output in outputs]
    expected_ids = set(claim.expected_failed_ids)
    if len(failed) != 2 or not expected_ids or any(ids != expected_ids for ids in failed):
        raise ValueError("Identical failures are not demonstrated by both actual visible outputs")
    if any(
        pytest_summary_counts(output).get("failed") != len(identities)
        for output, identities in zip(outputs, failed, strict=True)
    ):
        raise ValueError("Incomplete failure identities cannot demonstrate identical full runs")
    return {"same_failed_ids": sorted(expected_ids)}


def factual_request(
    issue: str, messages: list[dict[str, Any]], policy: str
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": policy},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "original_issue": issue,
                    "public_trajectory": [
                        {"message_index": index, **message}
                        for index, message in enumerate(messages)
                    ],
                    "output_schema": FactualInventory.model_json_schema(),
                },
                ensure_ascii=False,
            ),
        },
    ]


async def review_facts(
    config: CollectionConfig,
    issue: str,
    messages: list[dict[str, Any]],
    policy: str,
    directory: Path,
) -> None:
    text, _ = await structured_call(config, directory, factual_request(issue, messages, policy))
    inventory = FactualInventory.model_validate_json(text)
    if inventory.unsupported_factual_quotes:
        raise ValueError(
            "Executable critic found unsupported factual claims: "
            + "; ".join(inventory.unsupported_factual_quotes)
        )
    observations = [validate_fact(claim, messages) for claim in inventory.claims]
    write_json(
        directory / "deterministic-probes.json",
        {
            "claims": [claim.model_dump() for claim in inventory.claims],
            "observations": observations,
            "scope": "Declared AST/exit/test-count/failure-identity facts, not complete semantic proof",
        },
    )
