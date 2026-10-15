import ast
import io
import math
import operator
import re
import tokenize
from typing import Any


class LiteralContradiction(ValueError):
    """An in-scope literal expression disagrees with its actual asserted truth."""


def quoted_comparison(expression: str, assertion: str) -> dict[str, Any]:
    """Bind unchanged lexical tokens and an adjacent truth marker to original text."""

    def lexical(text: str) -> list[tokenize.TokenInfo]:
        result = []
        try:
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if (
                    token.type
                    not in {
                        tokenize.ENDMARKER,
                        tokenize.NEWLINE,
                        tokenize.NL,
                        tokenize.INDENT,
                        tokenize.DEDENT,
                    }
                    and not token.string.isspace()
                ):
                    result.append(token)
        except (tokenize.TokenError, IndentationError):
            pass
        return result

    wanted = [(t.type, t.string) for t in lexical(expression)]
    actual = lexical(assertion)
    offsets = [0]
    for line in assertion.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    matches = []
    for start in range(len(actual) - len(wanted) + 1):
        group = actual[start : start + len(wanted)]
        if not wanted or [(t.type, t.string) for t in group] != wanted:
            continue
        first = offsets[group[0].start[0] - 1] + group[0].start[1]
        last = offsets[group[-1].end[0] - 1] + group[-1].end[1]
        marker = re.match(
            r"[`)]*\s+(?:(?:is|evaluates to|returns)\s+)?`?(True|False)\b",
            assertion[last:],
            re.I,
        )
        matches.append((assertion[first:last], not marker or marker[1].lower() == "true"))
    if not matches:
        raise ValueError("Language expression is absent from the actual claim")
    results = [literal_comparison(text, asserted_truth=truth) for text, truth in matches]
    if len({row["value"] for row in results}) != 1:
        raise ValueError("Repeated comparison has inconsistent asserted truth")
    return results[0]


def literal_comparison(expression: str, *, asserted_truth: bool = True) -> dict[str, Any]:
    """Check a quoted scalar Python comparison without repository access or general eval."""
    if not 1 <= len(expression) <= 200:
        raise ValueError("Literal language expression exceeds its bounded scope")
    tree = ast.parse(expression, mode="eval")
    if not isinstance(tree.body, ast.Compare) or len(list(ast.walk(tree))) > 40:
        raise ValueError("Language proof requires a bounded literal comparison")

    def scalar(node: ast.expr) -> bool | int | float | str:
        if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float, str)):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = scalar(node.operand)
            if not isinstance(operand, (int, float)):
                raise ValueError("Unary language proof requires a numeric literal")
            value = operand if isinstance(node.op, ast.UAdd) else -operand
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"int", "float", "bool"}
            and len(node.args) == 1
            and not node.keywords
        ):
            value = {"int": int, "float": float, "bool": bool}[node.func.id](scalar(node.args[0]))
        else:
            raise ValueError("Language proof cannot evaluate names, attributes or arbitrary calls")
        if (
            (isinstance(value, float) and not math.isfinite(value))
            or (isinstance(value, int) and value.bit_length() > 256)
            or (isinstance(value, str) and len(value) > 200)
        ):
            raise ValueError("Literal language value exceeds its bounded scope")
        return value

    comparisons = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
    }
    allowed = (
        ast.Expression,
        ast.Compare,
        ast.Constant,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.UnaryOp,
        ast.UAdd,
        ast.USub,
        *comparisons,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed) or (
            isinstance(node, ast.Name) and node.id not in {"int", "float", "bool"}
        ):
            raise ValueError("Language proof cannot evaluate names, attributes or arbitrary calls")
    left = scalar(tree.body.left)
    result = True
    for operation, right_node in zip(tree.body.ops, tree.body.comparators, strict=True):
        compare = comparisons.get(type(operation))
        if compare is None:
            raise ValueError("Language proof requires an ordinary scalar comparison")
        right = scalar(right_node)
        if not compare(left, right):
            result = False
            break
        left = right
    if result != asserted_truth:
        raise LiteralContradiction(
            "Asserted literal Python comparison is " + ("true" if result else "false")
        )
    return {
        "expression": expression,
        "value": result,
        "scope": "Literal Python scalar semantics; no repository or test-result observation claimed",
    }
