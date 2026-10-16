import ast
import io
import re
import tokenize
from copy import deepcopy
from typing import Any


def literal_python_headers(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Index parseable literal headers already present in public issue or tool observations."""
    from gemma4_agent.trajectories.factual import public_strings

    rows = []
    for index, message in enumerate(messages):
        if message["role"] not in {"user", "tool"}:
            continue
        for part, text in enumerate(public_strings(message, include_result=False)):
            for match in re.finditer(r"\b(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", text):
                tail = text[match.start() :]
                lines = tail.splitlines(keepends=True)
                depth = 0
                try:
                    for token in tokenize.generate_tokens(io.StringIO(tail).readline):
                        if token.type != tokenize.OP:
                            continue
                        if token.string in {"(", "[", "{"}:
                            depth += 1
                        elif token.string in {")", "]", "}"}:
                            depth -= 1
                        elif token.string == ":" and depth == 0:
                            end_line, end_col = token.end
                            header = "".join(lines[: end_line - 1]) + lines[end_line - 1][:end_col]
                            tree = ast.parse(header + "\n    pass")
                            if len(tree.body) != 1 or not isinstance(
                                tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
                            ):
                                break
                            rows.append(
                                {
                                    "message_index": index,
                                    "source_id": f"m{index}-s{part}",
                                    "source_quote": header,
                                    "function_name": tree.body[0].name,
                                }
                            )
                            break
                except (SyntaxError, tokenize.TokenError, IndentationError):
                    continue
    return rows


def bind_signature_sources(
    variant: dict[str, Any],
    headers: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    assertion_text: str = "",
) -> list[dict[str, Any]]:
    """Select one real earlier header without allowing model-retyped executable source."""
    from gemma4_agent.trajectories.argument_facts import bind_argument_members

    fields = variant["properties"]
    if fields["kind"]["const"] != "python_signature":
        return [variant]
    index = fields["message_index"]["const"]
    named = set(re.findall(r"\b(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", assertion_text))
    evidence = [
        row["message_index"]
        for row in messages
        if row["message_index"] < index and row["role"] in {"user", "tool"}
    ]
    variants = []
    for header in headers:
        if header["message_index"] >= index:
            continue
        if named and header["function_name"] not in named:
            continue
        selected = bind_argument_members(
            variant,
            assertion_text,
            [row for row in messages if row["message_index"] < index],
        )
        props = selected["properties"]
        props["source_quote"] = {"type": "string", "const": header["source_quote"]}
        props["function_name"] = {"type": "string", "const": header["function_name"]}
        props["source_message_index"] = {"type": "integer", "const": header["message_index"]}
        props["evidence_indices"] = {"type": "array", "const": evidence}
        selected["required"] = sorted(set(selected["required"]) | {"source_message_index"})
        variants.append(selected)
    return variants


def bind_probe_sources(
    variant: dict[str, Any],
    headers: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    assertion_text: str,
    prefix_operations: list[dict[str, Any]],
    *,
    bind_exit_results: bool = False,
) -> list[dict[str, Any]]:
    from gemma4_agent.trajectories.execution_facts import bind_completed_result_sources
    from gemma4_agent.trajectories.language_facts import comparison_candidates
    from gemma4_agent.trajectories.prefix_facts import bind_prefix_sources

    if variant["properties"]["kind"]["const"] == "python_expression" and (
        expressions := comparison_candidates(assertion_text)
    ):
        variant = deepcopy(variant)
        variant["properties"]["source_quote"] = {"type": "string", "enum": expressions}

    return [
        bound
        for selected in bind_signature_sources(variant, headers, messages, assertion_text)
        for execution in bind_completed_result_sources(
            selected, messages, assertion_text, bind_exit_results=bind_exit_results
        )
        for bound in bind_prefix_sources(execution, prefix_operations, assertion_text)
    ]


def nonempty_fact_line_ranges(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude blank-only spans with at most two variants per blank run plus one.

    Every ordered span containing non-whitespace text remains available, including
    leading or trailing blank lines. The existing runtime validator still checks
    line order; this schema binds nonempty content without enumerating line pairs.
    """
    variants = []
    start = 0
    while start < len(lines):
        blank = not lines[start]["text"].strip()
        end = start + 1
        while end < len(lines) and (not lines[end]["text"].strip()) == blank:
            end += 1
        if not blank or end < len(lines):
            variants.append(
                {
                    "first_line": {"type": "integer", "minimum": start + 1, "maximum": end},
                    "last_line": {
                        "type": "integer",
                        "minimum": end + 1 if blank else start + 1,
                        "maximum": len(lines),
                    },
                }
            )
        start = end
    return variants


def bound_fact_evidence(template: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Bind each metadata citation and executed-result pair to one actual public source."""
    variants = []
    for source in sources:
        variant = deepcopy(template)
        fields = variant["properties"]
        fields["message_index"] = {"type": "integer", "const": source["message_index"]}
        fields["source_id"] = {"type": "string", "const": source["source_id"]}
        fields["quote"] = {"type": "string", "maxLength": 0}
        fields["executed_result"] = {"type": "null"}
        if source["source_kind"] == "executed_argument":
            results = [
                row
                for row in sources
                if row["message_index"] == source["message_index"]
                and row["source_kind"] == "observation"
            ]
            result_variants = [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["source_id", "first_line", "last_line"],
                    "properties": {
                        "source_id": {"type": "string", "const": row["source_id"]},
                        **bounds,
                    },
                }
                for row in results
                for bounds in nonempty_fact_line_ranges(row["lines"])
            ]
            if not result_variants:
                continue
            fields["executed_result"] = {"anyOf": result_variants}
        variant["required"] = [
            "message_index",
            "source_id",
            "first_line",
            "last_line",
            "executed_result",
        ]
        for bounds in nonempty_fact_line_ranges(source["lines"]):
            selected = deepcopy(variant)
            selected["properties"].update(bounds)
            variants.append(selected)
    if not variants:
        raise ValueError("Factual evidence schema needs actual nonempty public sources")
    return {"anyOf": variants}
