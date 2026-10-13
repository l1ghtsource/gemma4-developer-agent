import ast
import re
from typing import Any


def issue_argument_partitions(issue: str) -> list[dict[str, Any]]:
    """Derive Python argument partitions from literal public signatures without executing code."""
    facts: list[dict[str, Any]] = []
    for match in list(re.finditer(r"(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", issue))[:16]:
        tail = issue[match.start() : match.start() + 2000]
        for end in [position + 1 for position, char in enumerate(tail) if char == ")"][:64]:
            fragment = tail[:end]
            parser_input = fragment + ":\n    pass\n"
            try:
                tree = ast.parse(parser_input)
            except (SyntaxError, ValueError):
                continue
            if len(tree.body) != 1 or not isinstance(
                tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue
            function = tree.body[0]
            args = function.args
            facts.append(
                {
                    "source_kind": "original_issue",
                    "source_fragment": fragment,
                    "parser_input": parser_input,
                    "method": "Python ast.parse only; no imported repository or executed code",
                    "function_name": function.name,
                    "posonlyargs": [arg.arg for arg in args.posonlyargs],
                    "args": [arg.arg for arg in args.args],
                    "kwonlyargs": [arg.arg for arg in args.kwonlyargs],
                    "vararg": args.vararg.arg if args.vararg else None,
                    "kwarg": args.kwarg.arg if args.kwarg else None,
                    "scope": "Argument names of this exact issue example; not a tool observation or proof about a different runtime input",
                }
            )
            break
    return facts
