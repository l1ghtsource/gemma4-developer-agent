import ast
import re
import textwrap
from copy import deepcopy
from typing import Any, Literal


def asserted_wrapper_order(text: str, subject: str) -> Literal["innermost", "outermost"] | None:
    """Recognize a narrow positive order assertion about the observed loop subject."""
    if not re.search(rf"\b{re.escape(subject)}\b", text):
        return None
    matches = list(re.finditer(r"\bwraps?\s+(innermost|outermost)\b", text, re.I))
    if len(matches) != 1 or "?" in text:
        return None
    before = text[: matches[0].start()]
    clause = re.split(r"[;:—()]", before)[-1]
    if re.search(
        r"\b(?:not|whether|might|may|would|should|previously|previous|earlier|said|claimed|claim|asserted|wrote|expected|check|verify)\b",
        clause,
        re.I,
    ):
        return None
    value = matches[0][1].lower()
    return "innermost" if value == "innermost" else "outermost"


def _prefix_loop(source: str, subject: str, loop_line: int) -> dict[str, Any] | None:
    """Inspect bounded AST and positional format slots without executing repository code."""
    if len(source) > 8192:
        return None
    try:
        tree = ast.parse(textwrap.dedent(source))
    except (SyntaxError, ValueError):
        return None
    if any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
        for node in ast.walk(tree)
    ):
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Assign):
        return None
    definition = tree.body[0]
    if (
        len(definition.targets) != 1
        or not isinstance(definition.targets[0], ast.Name)
        or not isinstance(definition.value, ast.Constant)
        or not isinstance(definition.value.value, str)
        or len(definition.value.value) > 256
    ):
        return None
    name = definition.targets[0].id
    if (
        sum(
            isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(tree)
        )
        != 1
    ):
        return None
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and node.lineno == loop_line
        and isinstance(node.iter, ast.Name)
        and node.iter.id == subject
    ]
    if len(loops) != 1 or len(loops[0].body) != 1:
        return None
    loop = loops[0]
    assignment = loop.body[0]
    if (
        not isinstance(loop.target, ast.Name)
        or not isinstance(assignment, ast.Assign)
        or len(assignment.targets) != 1
        or not isinstance(assignment.targets[0], ast.Name)
        or not isinstance(assignment.value, ast.BinOp)
        or not isinstance(assignment.value.op, ast.Mod)
        or not isinstance(assignment.value.left, ast.Name)
        or assignment.value.left.id != name
        or not isinstance(assignment.value.right, ast.Tuple)
    ):
        return None
    state = assignment.targets[0].id
    operands = assignment.value.right.elts
    if (
        not 2 <= len(operands) <= 8
        or not isinstance(operands[-1], ast.Name)
        or operands[-1].id != state
    ):
        return None
    for value in operands[:-1]:
        if (
            not isinstance(value, (ast.Name, ast.Subscript))
            or not any(isinstance(n, ast.Name) and n.id == loop.target.id for n in ast.walk(value))
            or any(
                isinstance(n, ast.Call) or (isinstance(n, ast.Name) and n.id == state)
                for n in ast.walk(value)
            )
        ):
            return None
    template = definition.value.value
    tokens = re.findall(r"%%|%[dsr]", template)
    if "%" in re.sub(r"%%|%[dsr]", "", template):
        return None
    slots = [token for token in tokens if token != "%%"]
    if len(slots) != len(operands) or slots[-1] != "%s":
        return None
    return {
        "subject": subject,
        "state_name": state,
        "format_name": name,
        "format_literal": template,
        "new_slots_before_prior": len(slots) - 1,
        "actual_wrapper_order": "outermost",
        "scope": "Shown positional percent-format expression prefixes loop values to the prior accumulator; no repository code or runtime/test behavior is executed or proved.",
    }


def observed_prefix_operations(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Index contiguous literal source regions with one stable format binding and simple loop."""
    from gemma4_agent.trajectories.factual import public_strings

    rows = []
    for index, message in enumerate(messages):
        if message["role"] != "user" and not (
            message["role"] == "tool" and message.get("name") == "read_file"
        ):
            continue
        for part, text in enumerate(public_strings(message, include_result=False)):
            lines = text.splitlines(keepends=True)
            for start, line in enumerate(lines):
                if not re.match(r"\s*[A-Za-z_]\w*\s*=\s*['\"]", line):
                    continue
                for position in range(start + 1, min(len(lines), start + 160)):
                    match = re.fullmatch(
                        r"([ \t]*)for\s+[A-Za-z_]\w*\s+in\s+([A-Za-z_]\w*):\s*(?:#.*)?",
                        lines[position].rstrip("\r\n"),
                    )
                    if match is None:
                        continue
                    indent = len(match[1].expandtabs(8))
                    end = position + 1
                    while end < len(lines):
                        if (
                            lines[end].strip()
                            and len(lines[end].expandtabs(8))
                            - len(lines[end].lstrip().expandtabs(8))
                            <= indent
                        ):
                            break
                        end += 1
                    source = "".join(lines[start:end])
                    operation = _prefix_loop(source, match[2], position - start + 1)
                    if operation is not None:
                        rows.append(
                            {
                                "source_id": f"m{index}-s{part}-prefix-{start + 1}-{position + 1}",
                                "message_index": index,
                                "source_quote": source,
                                **operation,
                            }
                        )
    return rows


def eligible_prefix_operations(
    text: str, operations: list[dict[str, Any]], message_index: int
) -> list[dict[str, Any]]:
    return [
        row
        for row in operations
        if row["message_index"] < message_index
        and asserted_wrapper_order(text, row["subject"]) is not None
    ]


def prefix_order_review_checks(
    messages: list[dict[str, Any]], *, message_index: int | None = None
) -> list[dict[str, Any]]:
    """Compare original words with earlier shown constructions as advisory critic metadata."""
    from gemma4_agent.trajectories.factual import indexed_assertions

    operations = observed_prefix_operations(messages)
    checks = []
    for assertion in indexed_assertions(messages):
        index = assertion["message_index"]
        if message_index is not None and index != message_index:
            continue
        candidates = eligible_prefix_operations(assertion["text"], operations, index)
        if not candidates:
            continue
        if len(candidates) > 8 or len(checks) >= 64:
            raise ValueError("Bounded source-order review metadata exceeds its declared scope")
        checks.append(
            {
                "claim_source_id": assertion["source_id"],
                "claim_message_index": index,
                "original_assertion": assertion["text"],
                "earlier_source_candidates": [
                    {
                        **operation,
                        "original_asserted_order": asserted_wrapper_order(
                            assertion["text"], operation["subject"]
                        ),
                        "agrees_with_shown_construction": asserted_wrapper_order(
                            assertion["text"], operation["subject"]
                        )
                        == operation["actual_wrapper_order"],
                    }
                    for operation in candidates
                ],
                "scope": "Advisory critic metadata about exact earlier shown source only. Establish each candidate's relevance from actual observations and later edits. This is not a verdict, a new observation, proof of the current workspace, runtime behavior or tests. Cite actual earlier source, not this metadata; check every other clause independently.",
            }
        )
    return checks


def bind_prefix_sources(
    variant: dict[str, Any], operations: list[dict[str, Any]], text: str
) -> list[dict[str, Any]]:
    """Bind original order words and exact earlier code; never substitute the observed truth."""
    fields = variant["properties"]
    if fields["kind"]["const"] != "python_prefix_order":
        return [variant]
    rows = []
    for operation in eligible_prefix_operations(text, operations, fields["message_index"]["const"]):
        selected = deepcopy(variant)
        properties = selected["properties"]
        for key, value in {
            "prefix_source_id": operation["source_id"],
            "source_quote": operation["source_quote"],
            "source_message_index": operation["message_index"],
            "expected_wrapper_order": asserted_wrapper_order(text, operation["subject"]),
        }.items():
            properties[key] = {
                "type": "integer" if isinstance(value, int) else "string",
                "const": value,
            }
        selected["required"] = sorted(
            set(selected["required"])
            | {"prefix_source_id", "source_message_index", "expected_wrapper_order"}
        )
        rows.append(selected)
    return rows
