import ast
import json
import re
import textwrap
from typing import Annotated, Any, Literal

from pydantic import Field

from gemma4_agent.trajectories.contracts import StrictRecord

_EXIT_CODE_PATTERN = (
    r"\b(?:exit[_\s]+(?:code|status)|return[_\s]*code|exited\s+with\s+(?:code|status))"
    r"\s*(?:(?:of|is|was)\s+)?[:=]?\s*(-?\d+)(?!\w|\.\d)"
)


class FactualRejection(ValueError):
    """A bound public claim is unsupported or disagrees with an executable observation."""


class FactualClaim(StrictRecord):
    message_index: int = Field(ge=2)
    claim_quote: str = ""
    claim_source_id: str = ""
    evidence_indices: list[int] = Field(min_length=1)
    kind: Literal[
        "python_signature",
        "python_expression",
        "tool_exit",
        "tool_exception",
        "pytest_summary",
        "same_failed_ids",
        "python_prefix_order",
    ]
    source_quote: str
    source_message_index: int | None = Field(default=None, ge=1)
    execution_source_id: str = ""
    function_name: str
    expected_posonly: list[str]
    expected_regular: list[str]
    expected_kwonly: list[str]
    expected_exit_code: int | None
    expected_test_counts: dict[str, int]
    expected_failed_ids: list[str]
    prefix_source_id: str = ""
    expected_wrapper_order: Literal["innermost", "outermost"] | None = None


class ExecutedResultQuote(StrictRecord):
    source_id: str
    first_line: int = Field(ge=1)
    last_line: int = Field(ge=1)


class PublicFactQuote(StrictRecord):
    message_index: int = Field(ge=0)
    quote: str = ""
    source_id: str = ""
    first_line: int = Field(default=1, ge=1)
    last_line: int | None = Field(default=None, ge=1)
    executed_result: ExecutedResultQuote | None = None


class SupportedPublicFact(StrictRecord):
    message_index: int = Field(ge=2)
    claim_quote: str = ""
    claim_source_id: str = ""
    evidence: list[PublicFactQuote] = Field(min_length=1)
    derivation: str = Field(min_length=16, max_length=1200)


class FactualInventory(StrictRecord):
    claims: list[FactualClaim] = Field(max_length=128)
    unsupported_factual_quotes: list[Annotated[str, Field(min_length=1, max_length=1600)]] = Field(
        default_factory=list, max_length=128
    )
    unsupported_claim_ids: list[str] = Field(default_factory=list, max_length=128)
    supported_nonprobeable: list[SupportedPublicFact] = Field(default_factory=list, max_length=128)
    extraction_notes: str = Field(max_length=2400)


def possible_probe_kinds(messages: list[dict[str, Any]]) -> list[str]:
    """Constrain compiler mechanisms to assertion types present in real assistant text."""
    text = "\n".join(
        row.get("reasoning_content", "") + "\n" + row.get("content", "")
        for row in messages
        if row["role"] == "assistant"
    )
    cues = {
        "python_expression": r"(?:\b(?:int|float|bool)\([^\n()]{1,80}\)|(?<![\w.])[-+]?\d+(?:\.\d+)?)\s*(?:==|!=|<=|>=|<|>)\s*(?:[-+]?\d+(?:\.\d+)?|True|False)\b",
        "python_signature": r"\b(?:posonlyargs|kwonlyargs|arguments?|parameters?|args|\w+_arg)\b",
        "tool_exit": _EXIT_CODE_PATTERN,
        "tool_exception": r"\b[A-Za-z_]\w*(?:Error|Exception):[^\n]+",
        "pytest_summary": r"\b\d+\s+(?:tests?\s+)?(?:passed|failed|skipped|errors?|xfailed|xpassed)\b|\b\d+\s+(?:(?:ext|unit|integration|focused|existing|selected|pytest)\s+){0,2}tests?[^\n]{0,50}\bpass(?:es|ed)?\b",
        "same_failed_ids": r"\b(?:same|identical(?:ly)?|unchanged)\b[^\n]{0,160}\bfail\w*\b|\bfail\w*\b[^\n]{0,160}\b(?:same|identical(?:ly)?|unchanged)\b",
        "python_prefix_order": r"\bwraps?\s+(?:innermost|outermost)\b",
    }
    return [kind for kind, cue in cues.items() if re.search(cue, text, re.I)]


def public_strings(message: dict[str, Any], *, include_result: bool = True) -> list[str]:
    """Keep decoded string leaves and the exact complete tool result, including typed fields."""
    content = message.get("content", "")
    values = []
    if message["role"] == "tool":
        try:
            result = json.loads(content)
        except ValueError:
            return [content]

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
        if include_result and content not in values:
            values.append(content)
        return values
    return [content]


def literal_quote(quote: str, values: list[str], label: str) -> str:
    """Interpret JSON-escaped metadata only when it identifies the exact actual string."""
    if quote and any(quote in value for value in values):
        return quote
    try:
        decoded = json.loads('"' + quote + '"')
    except ValueError:
        decoded = None
    if isinstance(decoded, str) and decoded and any(decoded in value for value in values):
        return decoded
    raise ValueError(label)


def asserted_exit_codes(text: str) -> list[int]:
    """Read explicit stated values without consulting the command observation."""
    return sorted({int(value) for value in re.findall(_EXIT_CODE_PATTERN, text, re.I)})


def require_quote_fidelity(claim: FactualClaim) -> None:
    """Check explicit numbers/identities against model words before trusting compiled fields."""
    quote = claim.claim_quote
    if claim.kind == "tool_exit":
        stated = set(asserted_exit_codes(quote))
        if not stated:
            raise ValueError("Exit-code probe needs an explicit numeric exit-code claim")
        if stated != {claim.expected_exit_code}:
            raise ValueError("Compiled exit code differs from the actual claim quote")
    elif claim.kind == "tool_exception":
        if not re.fullmatch(r"[A-Za-z_]\w*(?:Error|Exception):[^\n]+", claim.source_quote):
            raise ValueError("Exception probe needs a literal named exception and message")
        if claim.source_quote not in quote:
            raise ValueError("Compiled exception differs from the actual claim quote")
    elif claim.kind == "python_signature":
        named = set(re.findall(r"\b(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", quote))
        if named and claim.function_name not in named:
            raise ValueError("Compiled AST function differs from the actual claim quote")
        groups = {
            "posonlyargs": claim.expected_posonly,
            "args": claim.expected_regular,
            "kwonlyargs": claim.expected_kwonly,
        }
        for group, index, name in re.findall(
            r"(?:\w+\.)?args\.(posonlyargs|args|kwonlyargs)\[(\d+)\](?:\.arg)?`?"
            r"\s+(?:is|would be|will be|contains)\s+(?:actually\s+)?`([A-Za-z_]\w*)`",
            quote,
        ):
            values = groups[group]
            if int(index) >= len(values) or values[int(index)] != name:
                raise ValueError("Compiled AST argument differs from the actual claim quote")
    elif claim.kind == "pytest_summary":
        stated_counts = {
            kind: int(count)
            for count, kind in re.findall(
                r"\b(\d+)\s+(?:tests?\s+)?(passed|failed|skipped|errors?|xfailed|xpassed)\b",
                quote,
                re.I,
            )
        }
        for count, outcome in re.findall(
            r"\b(\d+)\s+(?:(?:ext|unit|integration|focused|existing|selected|pytest)\s+){0,2}"
            r"tests?\)?\s+(pass(?:es|ed)?|fail(?:s|ed)?)\b",
            quote,
            re.I,
        ):
            stated_counts["passed" if outcome.lower().startswith("pass") else "failed"] = int(count)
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


def command_observation(message: dict[str, Any]) -> dict[str, Any]:
    """Read both actual SDK command shapes without inferring a missing exit status."""
    if message.get("name", "run_command") != "run_command":
        raise ValueError("Execution claim cites a different tool")
    result = json.loads(message["content"])
    if not isinstance(result, dict):
        raise ValueError("Command observation is not an object")
    if result.get("status") == "error" and result.get("error_type") == "CommandError":
        details = result.get("details")
        if not isinstance(details, dict):
            raise ValueError("SDK command failure has no execution details")
        return details
    return result


def check_argument_aliases(claim: FactualClaim, evidence: list[dict[str, Any]]) -> None:
    """Bind quoted argument aliases to literal prior source assignments."""
    groups = {
        "posonlyargs": claim.expected_posonly,
        "args": claim.expected_regular,
        "kwonlyargs": claim.expected_kwonly,
    }
    for row in evidence:
        for source in public_strings(row, include_result=False):
            for alias, group, index in re.findall(
                r"\b(\w+)\s*=\s*(?:\w+\.)?args\.(posonlyargs|args|kwonlyargs)"
                r"\[(\d+)\]\.arg",
                source,
            ):
                stated = re.search(
                    rf"\b{re.escape(alias)}`?\s+(?:is|would be|will be)\s+"
                    r"(?:actually\s+)?`([A-Za-z_]\w*)`",
                    claim.claim_quote,
                )
                if stated and (
                    int(index) >= len(groups[group]) or groups[group][int(index)] != stated[1]
                ):
                    raise ValueError("Compiled AST alias differs from the actual claim quote")


def validate_fact(claim: FactualClaim, messages: list[dict[str, Any]]) -> dict[str, Any]:
    if claim.message_index >= len(messages):
        raise ValueError("Claim index is outside the real trajectory")
    model = messages[claim.message_index]
    if model["role"] != "assistant":
        raise ValueError("Fact is not an exact actual model quote")
    claim_text = assertion_quote(claim, messages)
    if any(
        index < 1 or index >= claim.message_index or messages[index]["role"] not in {"user", "tool"}
        for index in claim.evidence_indices
    ):
        raise ValueError("Fact cites unavailable, future or assistant evidence")
    evidence = [messages[index] for index in claim.evidence_indices]
    if claim.execution_source_id:
        from gemma4_agent.trajectories.execution_facts import (
            validate_exception_result,
            validate_exit_result,
        )

        return (
            validate_exit_result(claim, messages)
            if claim.kind == "tool_exit"
            else validate_exception_result(claim, messages)
        )
    source_text = claim.source_quote
    if claim.kind in {"python_signature", "tool_exception", "python_prefix_order"}:
        source_evidence = evidence
        if claim.source_message_index is not None:
            if claim.source_message_index not in claim.evidence_indices:
                raise ValueError("Executable source is outside the declared earlier evidence")
            source_evidence = [messages[claim.source_message_index]]
        source_text = literal_quote(
            source_text,
            [
                value
                for row in source_evidence
                for value in public_strings(row, include_result=False)
            ],
            "Claimed exception is absent from the actual command output"
            if claim.kind == "tool_exception"
            else "Factual probe invented an unseen source fragment",
        )
    # Stored compiler/provider bytes and student text remain unchanged. Both producer
    # and independent audit repeat this deterministic metadata interpretation.
    claim = claim.model_copy(update={"claim_quote": claim_text, "source_quote": source_text})
    require_quote_fidelity(claim)
    if claim.kind not in possible_probe_kinds([{"role": "assistant", "content": claim_text}]):
        raise ValueError("Claim quote does not state the selected executable fact kind")
    if claim.kind == "python_expression":
        from gemma4_agent.trajectories.language_facts import LiteralContradiction, quoted_comparison

        try:
            return quoted_comparison(claim.source_quote, claim_text)
        except LiteralContradiction as exc:
            raise FactualRejection(str(exc)) from exc
    if claim.kind == "python_prefix_order":
        from gemma4_agent.trajectories.prefix_facts import (
            asserted_wrapper_order,
            eligible_prefix_operations,
            observed_prefix_operations,
        )

        operation = next(
            (
                row
                for row in eligible_prefix_operations(
                    claim_text, observed_prefix_operations(messages), claim.message_index
                )
                if row["source_id"] == claim.prefix_source_id
            ),
            None,
        )
        if operation is None or (
            operation["source_quote"] != claim.source_quote
            or operation["message_index"] != claim.source_message_index
            or operation["message_index"] not in claim.evidence_indices
            or asserted_wrapper_order(claim_text, operation["subject"])
            != claim.expected_wrapper_order
        ):
            raise ValueError("Prefix probe changed the original order or earlier source binding")
        if operation["actual_wrapper_order"] != claim.expected_wrapper_order:
            raise FactualRejection(
                "Observed percent-format slots prepend the new wrapper outside the prior accumulator"
            )
        return operation
    if claim.kind == "python_signature":
        check_argument_aliases(claim, evidence)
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
            raise FactualRejection(
                "Actual Python AST contradicts the model claim: " + json.dumps(actual)
            )
        return actual
    if any(row["role"] != "tool" for row in evidence):
        raise ValueError("Execution claims need real tool observations")
    results = [command_observation(row) for row in evidence]
    if claim.kind == "tool_exit":
        if (
            len(results) != 1
            or results[0].get("exit_code") != claim.expected_exit_code
            or claim.expected_exit_code is None
        ):
            raise FactualRejection("Model exit-code claim contradicts actual command")
        return {"exit_code": results[0]["exit_code"]}
    outputs = [str(row.get("stdout", "")) + "\n" + str(row.get("stderr", "")) for row in results]
    if claim.kind == "tool_exception":
        if len(outputs) != 1 or claim.source_quote not in outputs[0]:
            raise FactualRejection("Claimed exception is absent from the actual command output")
        return {"observed_exception": claim.source_quote, "scope": "Visible text, not shell status"}
    if claim.kind == "pytest_summary":
        if len(outputs) != 1 or not claim.expected_test_counts:
            raise ValueError("Test-count claim needs one complete command summary")
        counts = pytest_summary_counts(outputs[0])
        if not counts or counts != claim.expected_test_counts:
            raise FactualRejection(
                "Actual pytest summary contradicts or cannot support the stated counts"
            )
        return counts
    failed = [set(re.findall(r"(?m)^FAILED\s+(\S+)", output)) for output in outputs]
    expected_ids = set(claim.expected_failed_ids)
    if len(failed) != 2 or not expected_ids or any(ids != expected_ids for ids in failed):
        raise FactualRejection(
            "Identical failures are not demonstrated by both actual visible outputs"
        )
    if any(
        pytest_summary_counts(output).get("failed") != len(identities)
        for output, identities in zip(outputs, failed, strict=True)
    ):
        raise FactualRejection(
            "Incomplete failure identities cannot demonstrate identical full runs"
        )
    return {"same_failed_ids": sorted(expected_ids)}


def factual_request(
    issue: str, messages: list[dict[str, Any]], policy: str, *, message_index: int | None = None
) -> list[dict[str, str]]:
    from gemma4_agent.trajectories.assertion_language import assertion_grounding_policy
    from gemma4_agent.trajectories.factual_schema import literal_python_headers
    from gemma4_agent.trajectories.prefix_facts import observed_prefix_operations

    if message_index is not None:
        if not 2 <= message_index < len(messages) or messages[message_index]["role"] != "assistant":
            raise ValueError("Factual request scope must identify an actual assistant response")
        messages = messages[: message_index + 1]
    return [
        {"role": "system", "content": policy + "\n\n" + assertion_grounding_policy()},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "original_issue": issue,
                    "public_trajectory": [
                        {"message_index": index, **message}
                        for index, message in enumerate(messages)
                    ],
                    "indexed_public_evidence": indexed_public_evidence(messages),
                    "indexed_python_headers": literal_python_headers(messages),
                    "indexed_prefix_operations": observed_prefix_operations(messages),
                    "indexed_assertions": [
                        {key: row[key] for key in ["source_id", "message_index", "text"]}
                        for row in indexed_assertions(messages)
                        if message_index is None or row["message_index"] == message_index
                    ],
                    "assertion_scope": "all actual assistant messages"
                    if message_index is None
                    else f"Only assertions in actual assistant message {message_index}. Earlier messages are evidence, not additional targets. Pending tool results are unavailable.",
                    "output_schema": FactualInventory.model_json_schema(),
                },
                ensure_ascii=False,
            ),
        },
    ]


def fact_evidence_sources(messages: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """Link real completed commands to observations without treating a proposal as execution."""
    sources = [
        (
            {
                "source_id": f"m{index}-s{part}",
                "message_index": index,
                "text_index": part,
                "role": message["role"],
                **({"tool_name": message.get("name", "")} if message["role"] == "tool" else {}),
                "source_kind": "observation",
            },
            text,
        )
        for index, message in enumerate(messages)
        if message["role"] in {"system", "user", "tool"}
        for part, text in enumerate(public_strings(message))
        if text.strip()
    ]
    for index, message in enumerate(messages):
        if message["role"] != "tool" or message.get("name") != "run_command":
            continue
        try:
            result = json.loads(message["content"])
        except ValueError:
            continue
        if not isinstance(result, dict) or not (
            result.get("status") == "ok"
            or result.get("error_type") == "CommandError"
            or (
                "status" not in result
                and "error_type" not in result
                and isinstance(result.get("stdout"), str)
                and isinstance(result.get("stderr"), str)
                and type(result.get("exit_code")) is int
            )
        ):
            continue
        matches = [
            (prior_index, call)
            for prior_index, prior in enumerate(messages[:index])
            if prior["role"] == "assistant"
            for call in prior.get("tool_calls", [])
            if call["id"] == message.get("tool_call_id")
            and call["function"]["name"] == "run_command"
        ]
        if len(matches) != 1:
            continue
        action_index, call = matches[0]
        arguments = call["function"]["arguments"]
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                continue
        command = arguments.get("command") if isinstance(arguments, dict) else None
        if isinstance(command, str) and command.strip():
            sources.append(
                (
                    {
                        "source_id": f"m{index}-command",
                        "message_index": index,
                        "role": "tool",
                        "source_kind": "executed_argument",
                        "action_message_index": action_index,
                        "tool_call_id": call["id"],
                    },
                    command,
                )
            )
    return sources


def indexed_public_evidence(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Number unchanged observation and executed-action lines for critic metadata only."""
    return [
        {
            **source,
            "lines": [
                {"line": number, "text": line}
                for number, line in enumerate(text.splitlines(), start=1)
            ],
        }
        for source, text in fact_evidence_sources(messages)
    ]


def selected_fact_quote(evidence: PublicFactQuote, messages: list[dict[str, Any]]) -> str:
    if not evidence.source_id:
        return evidence.quote
    if evidence.quote:
        raise ValueError("Indexed evidence cannot also contain a model-retyped quote")
    found = next(
        (
            (row, text)
            for row, text in fact_evidence_sources(messages)
            if row["source_id"] == evidence.source_id
        ),
        None,
    )
    source, text = found if found is not None else (None, "")
    last = evidence.last_line or evidence.first_line
    if (
        source is None
        or source["message_index"] != evidence.message_index
        or not evidence.first_line <= last <= len(text.splitlines())
    ):
        raise ValueError("Indexed evidence source or range is unavailable")
    return "".join(text.splitlines(keepends=True)[evidence.first_line - 1 : last])


def probe_quote_options(messages: list[dict[str, Any]]) -> dict[tuple[int, str], list[str]]:
    """Offer only actual assertion fragments with the cues for each executable mechanism."""
    options: dict[tuple[int, str], list[str]] = {}
    for index, row in enumerate(messages):
        if row["role"] != "assistant":
            continue
        for field in ["reasoning_content", "content"]:
            for fragment in re.split(r"(?<=[.!?])\s+|\n+", row.get(field, "")):
                fragment = fragment.strip()
                if len(fragment) < 8:
                    continue
                for kind in possible_probe_kinds([{"role": "assistant", "content": fragment}]):
                    values = options.setdefault((index, kind), [])
                    if fragment not in values:
                        values.append(fragment)
    return options


def indexed_assertions(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify original assistant fragments for metadata without retyping or altering targets."""
    return [
        {
            "source_id": f"a{index}-{field}-{part}",
            "message_index": index,
            "text": fragment.strip(),
            "eligible_kinds": assertion_probe_kinds(fragment.strip(), messages[:index]),
        }
        for index, message in enumerate(messages)
        if message["role"] == "assistant"
        for field in ["reasoning_content", "content"]
        for part, fragment in enumerate(re.split(r"(?<=[.!?])\s+|\n+", message.get(field) or ""))
        if len(fragment.strip()) >= 4
    ]


def assertion_quote(
    claim: FactualClaim | SupportedPublicFact, messages: list[dict[str, Any]]
) -> str:
    """Resolve a compiler's selected original assertion; reject changed source identity or bytes."""
    if claim.claim_source_id:
        source = next(
            (
                row
                for row in indexed_assertions(messages)
                if row["source_id"] == claim.claim_source_id
            ),
            None,
        )
        if source is None or source["message_index"] != claim.message_index:
            raise ValueError("Selected assertion source is unavailable or has a different index")
        if claim.claim_quote and claim.claim_quote != source["text"]:
            raise ValueError("Selected assertion differs from retyped compiler words")
        return source["text"]
    model = messages[claim.message_index]
    return literal_quote(
        claim.claim_quote,
        [model.get("reasoning_content", "") + "\n" + model.get("content", "")],
        "Supported fact is not an exact actual model quote"
        if isinstance(claim, SupportedPublicFact)
        else "Fact is not an exact actual model quote",
    )


def argument_value_assertion(quote: str, earlier: list[dict[str, Any]]) -> bool:
    """Distinguish stated argument values from a description of visible source accesses."""
    relation = r"(?:is|are|would be|will be|contains?|includes?|holds?|stores?|=)"
    names = [r"\w+_arg"]
    for row in earlier:
        if row["role"] in {"user", "tool"}:
            for source in public_strings(row):
                names.extend(
                    re.escape(alias)
                    for alias in re.findall(
                        r"\b(\w+)\s*=\s*(?:\w+\.)?args\.(?:posonlyargs|args|kwonlyargs)\[\d+\]\.arg",
                        source,
                    )
                )
    access = r"(?:\w+\.)*(?:posonlyargs|kwonlyargs|args)(?:\[\d+\](?:\.arg)?)?"
    return bool(
        re.search(
            rf"\b{access}`?\s+{relation}\s+`?(?:[A-Za-z_]\w*|\[)|"
            rf"`?[A-Za-z_]\w*`?\s+(?:is|lives|belongs|is stored)\s+in\s+`?{access}\b|"
            rf"\b(?:{'|'.join(names)})`?\s+{relation}\s+`?[A-Za-z_]\w*|"
            rf"\b(?:positional-only|keyword-only|regular)(?:\s+(?:positional|argument|arguments|parameter|parameters|group))*\s+{relation}\s+",
            quote,
            re.I,
        )
    ) or bool(
        re.search(r"\b(?:args|posonlyargs|kwonlyargs)\b", quote)
        and re.search(r"\b(?:treats?|treated|interprets?)\s+`?\w+`?\s+as\s+`?\w+", quote)
    )


def assertion_probe_kinds(quote: str, earlier: list[dict[str, Any]]) -> list[str]:
    kinds = [
        kind
        for kind in possible_probe_kinds([{"role": "assistant", "content": quote}])
        if kind not in {"python_signature", "python_prefix_order"}
    ]
    if argument_value_assertion(quote, earlier):
        kinds.insert(0, "python_signature")
    if re.search(r"\bwraps?\s+(?:innermost|outermost)\b", quote, re.I):
        from gemma4_agent.trajectories.prefix_facts import (
            eligible_prefix_operations,
            observed_prefix_operations,
        )

        if eligible_prefix_operations(quote, observed_prefix_operations(earlier), len(earlier)):
            kinds.append("python_prefix_order")
    return kinds


def validate_supported_fact(
    fact: SupportedPublicFact,
    messages: list[dict[str, Any]],
    *,
    checked_kinds: frozenset[str] = frozenset(),
) -> None:
    """Bind limited semantic coverage to actual prior quotes without bypassing executable facts."""
    if fact.message_index >= len(messages) or messages[fact.message_index]["role"] != "assistant":
        raise ValueError("Supported fact is outside an actual assistant response")
    quote = assertion_quote(fact, messages)
    kinds = set(assertion_probe_kinds(quote, messages[: fact.message_index]))
    if kinds - checked_kinds:
        raise ValueError("Probeable assertion cannot bypass its executable fact check")
    for evidence in fact.evidence:
        index = evidence.message_index
        if index >= fact.message_index or messages[index]["role"] not in {"system", "user", "tool"}:
            raise ValueError("Supported fact cites future or assistant evidence")
        text = selected_fact_quote(evidence, messages)
        if not text.strip() or not fact.derivation.strip():
            raise ValueError("Supported fact needs substantive evidence and derivation")
        sources = fact_evidence_sources(messages)
        source = next((row for row, _ in sources if row["source_id"] == evidence.source_id), None)
        if source is not None and source["source_kind"] == "executed_argument":
            if evidence.executed_result is not None:
                result = evidence.executed_result
                paired_source = next(
                    (row for row, _ in sources if row["source_id"] == result.source_id), None
                )
                if (
                    paired_source is None
                    or paired_source["source_kind"] != "observation"
                    or paired_source["message_index"] != index
                ):
                    raise ValueError("Executed argument cites a different call's result")
                paired_quote = selected_fact_quote(
                    PublicFactQuote(
                        message_index=index,
                        source_id=result.source_id,
                        first_line=result.first_line,
                        last_line=result.last_line,
                    ),
                    messages,
                )
                if not paired_quote.strip():
                    raise ValueError("Executed argument result needs nonempty evidence")
                literal_quote(
                    paired_quote,
                    public_strings(messages[index]),
                    "Executed result invented evidence",
                )
                continue
            paired = any(
                other.message_index == index
                and other is not evidence
                and selected_fact_quote(other, messages).strip()
                and (
                    not other.source_id
                    or any(
                        row["source_id"] == other.source_id and row["source_kind"] == "observation"
                        for row, _ in sources
                    )
                )
                for other in fact.evidence
            )
            if not paired:
                raise ValueError("Executed argument needs its paired real result as evidence")
        else:
            if evidence.executed_result is not None:
                raise ValueError("Only an actual executed argument can bundle a result")
            literal_quote(text, public_strings(messages[index]), "Supported fact invented evidence")


def inventory_observations(
    inventory: FactualInventory, messages: list[dict[str, Any]], *, message_index: int | None = None
) -> dict[str, Any]:
    """Validate exact provenance and declared probes; semantic derivations remain model judgments."""
    sources = {row["source_id"]: row["text"] for row in indexed_assertions(messages)}
    if message_index is not None:
        eligible = {
            row["source_id"]
            for row in indexed_assertions(messages)
            if row["message_index"] == message_index
        }
        if (
            any(
                c.message_index != message_index
                for c in [*inventory.claims, *inventory.supported_nonprobeable]
            )
            or any(identifier not in eligible for identifier in inventory.unsupported_claim_ids)
            or inventory.unsupported_factual_quotes
        ):
            raise ValueError("Online factual inventory escaped its pending-message scope")
    if any(identifier not in sources for identifier in inventory.unsupported_claim_ids):
        raise ValueError("Unsupported assertion selector is outside the actual public messages")
    unsupported = [
        *inventory.unsupported_factual_quotes,
        *(sources[identifier] for identifier in inventory.unsupported_claim_ids),
    ]
    if unsupported:
        raise FactualRejection(
            "Executable critic found unsupported factual claims: " + "; ".join(unsupported)
        )
    observations = [validate_fact(claim, messages) for claim in inventory.claims]
    for fact in inventory.supported_nonprobeable:
        checked = frozenset(
            claim.kind
            for claim in inventory.claims
            if claim.message_index == fact.message_index
            and assertion_quote(claim, messages) == assertion_quote(fact, messages)
        )
        validate_supported_fact(fact, messages, checked_kinds=checked)
    return {
        "claims": [claim.model_dump() for claim in inventory.claims],
        "observations": observations,
        "supported_nonprobeable": [fact.model_dump() for fact in inventory.supported_nonprobeable],
        "scope": "Executable declared facts plus quote-bound limited semantic coverage, not complete proof",
    }
