import ast
import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gemma4_agent.harnesses.native_agentless_context import AGENTLESS_CONTEXT_POLICY

AGENTLESS_STRUCTURE_POLICY: dict[str, Any] = {
    **AGENTLESS_CONTEXT_POLICY,
    "name": "agentless-structure-v2",
    "localization_policy": "Index async definitions; resolve misplaced symbol names only when unique in the base repository; fall back to validated coarse locations when a fine sample has no usable location; use numbered declaration views for oversized localization only",
    "localization_output_tokens": 2048,
}


def include_async_definitions(original: Callable[..., Any]) -> Callable[..., Any]:
    """Augment upstream AST metadata without changing synchronous definitions or source lines."""

    def parse(file_path: str, file_content: str | None = None) -> Any:
        classes, functions, lines = original(file_path, file_content)
        if not lines:
            return classes, functions, lines
        code = file_content if file_content is not None else Path(file_path).read_text()
        nodes = list(ast.walk(ast.parse(code)))
        methods: set[int] = set()
        for node in nodes:
            if not isinstance(node, ast.ClassDef):
                continue
            entry = next(c for c in classes if c["start_line"] == node.lineno)
            for child in node.body:
                if isinstance(child, ast.AsyncFunctionDef):
                    entry["methods"].append(definition(child, lines))
                    methods.add(child.lineno)
            entry["methods"].sort(key=lambda method: method["start_line"])
        for node in nodes:
            if isinstance(node, ast.AsyncFunctionDef) and node.lineno not in methods:
                functions.append(definition(node, lines))
        functions.sort(key=lambda function: function["start_line"])
        return classes, functions, lines

    return parse


def definition(node: ast.AsyncFunctionDef, lines: list[str]) -> dict[str, Any]:
    return {
        "name": node.name,
        "start_line": node.lineno,
        "end_line": node.end_lineno,
        "text": lines[node.lineno - 1 : node.end_lineno],
    }


def recover_locations(
    row: dict[str, Any], structure: dict[str, Any], preprocess: Any, *, fine: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use only real base symbols and existing coarse predictions to recover empty evidence."""
    result = copy.deepcopy(row)
    files, classes, functions = preprocess.get_full_file_paths_and_classes_and_functions(structure)
    symbols: dict[str, set[str]] = {}
    for item in [*functions, *classes]:
        symbols.setdefault(item["name"], set()).add(item["file"])
        for method in item.get("methods", []):
            symbols.setdefault(item["name"] + "." + method["name"], set()).add(item["file"])
    contents = {name: "\n".join(lines) for name, lines in files}
    relocations: list[dict[str, str]] = []

    def valid(name: str, location: str) -> bool:
        if name not in contents:
            return False
        lines, _ = preprocess.transfer_arb_locs_to_locs(
            [location], structure, name, file_content=contents[name]
        )
        return bool(lines)

    def resolved(locations: dict[str, list[str]]) -> dict[str, list[str]]:
        recovered: dict[str, list[str]] = {}
        for name, predictions in locations.items():
            for location in "\n".join(predictions).splitlines():
                location = location.strip()
                target = name
                if not valid(target, location):
                    kind, separator, symbol = location.partition(":")
                    options = symbols.get(symbol.strip(), set())
                    if not separator or kind not in {"function", "class"} or len(options) != 1:
                        continue
                    target = next(iter(options))
                    if not valid(target, location):
                        continue
                    relocations.append({"from": name, "to": target, "location": location})
                recovered.setdefault(target, []).append(location)
        return {name: ["\n".join(dict.fromkeys(locs))] for name, locs in recovered.items()}

    coarse = resolved(result.get("found_related_locs", {}))
    result["found_related_locs"] = coarse
    fallbacks = 0
    if fine:
        samples = result["found_edit_locs"]
        multiple = isinstance(samples, list)
        recovered_samples = []
        for sample in samples if multiple else [samples]:
            recovered = resolved(sample)
            if not recovered and coarse:
                recovered = copy.deepcopy(coarse)
                fallbacks += 1
            recovered_samples.append(recovered)
        result["found_edit_locs"] = recovered_samples if multiple else recovered_samples[0]
    # Keep all locations within the unchanged top-three repair contract.
    active = []
    if fine:
        samples = result["found_edit_locs"]
        for sample in samples if isinstance(samples, list) else [samples]:
            active.extend(sample)
    result["found_files"] = list(dict.fromkeys([*active, *coarse, *result["found_files"]]))
    selected = set(result["found_files"][:3])
    result["found_related_locs"] = {name: locs for name, locs in coarse.items() if name in selected}
    if fine:
        samples = result["found_edit_locs"]
        retained = (
            [
                {name: locs for name, locs in sample.items() if name in selected}
                for sample in samples
                if isinstance(samples, list)
            ]
            if isinstance(samples, list)
            else [{name: locs for name, locs in samples.items() if name in selected}]
        )
        result["found_edit_locs"] = retained if isinstance(samples, list) else retained[0]
    return result, {"relocations": relocations, "coarse_fallback_samples": fallbacks}


def record_recovery(path: Path, recovered: dict[str, Any], event: dict[str, Any]) -> None:
    """Preserve the original stage bytes before the declared deterministic adapter."""
    original = path.with_name(path.stem + ".native.jsonl")
    original.write_bytes(path.read_bytes())
    path.write_text(json.dumps(recovered) + "\n")
    path.with_name(path.stem + ".recovery.json").write_text(json.dumps(event, indent=2) + "\n")
