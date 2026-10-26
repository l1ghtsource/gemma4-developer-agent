import ast
import builtins
import symtable
from collections import Counter
from typing import Any

from gemma4_agent.task_curation.contracts import sha_text

MODULE_NAMES = {
    "__annotations__",
    "__builtins__",
    "__cached__",
    "__doc__",
    "__file__",
    "__loader__",
    "__name__",
    "__package__",
    "__spec__",
}


def unresolved_globals(source: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Inspect lexical global references without importing or executing source.

    This is a limited missing-binding check, not flow analysis or a complete linter.
    Scope identities ignore line offsets so unrelated insertions do not create errors.
    """
    tree = ast.parse(source)
    root = symtable.symtable(source, "<derived-test>", "exec")
    tables: list[tuple[str, symtable.SymbolTable]] = []

    def collect(table: symtable.SymbolTable, scope: str) -> None:
        tables.append((scope, table))
        ordinals: Counter[tuple[str, str]] = Counter()
        for child in table.get_children():
            kind = str(child.get_type())
            key = kind, child.get_name()
            ordinal = ordinals[key]
            ordinals[key] += 1
            collect(child, f"{scope}/{kind}:{child.get_name()}:{ordinal}")

    collect(root, "module")
    bound = set(dir(builtins)) | MODULE_NAMES
    for _, table in tables:
        for symbol in table.get_symbols():
            if (table is root or symbol.is_global()) and (
                symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
            ):
                bound.add(symbol.get_name())
    dynamic = sorted(
        {
            "wildcard_import" if isinstance(node, ast.ImportFrom) else "dynamic_namespace_call"
            for node in ast.walk(tree)
            if (isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names))
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"exec", "eval", "globals", "locals"}
            )
        }
    )
    findings = []
    for scope, table in tables:
        for symbol in sorted(table.get_symbols(), key=lambda s: s.get_name()):
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in bound:
                findings.append(
                    {
                        "scope": scope,
                        "name": symbol.get_name(),
                        "scope_start_line": table.get_lineno(),
                    }
                )
    return findings, dynamic


def audit_python_repair(before: dict[str, str], after: dict[str, str]) -> dict[str, Any]:
    """Compare complete pre-edit and derived files; never erase original diagnostics."""
    files = []
    for path in sorted(after):
        if not path.endswith(".py") or before.get(path) == after[path]:
            continue
        if path not in before:
            raise ValueError("Static repair audit requires the complete pre-edit test file")
        old, old_dynamic = unresolved_globals(before[path])
        new, new_dynamic = unresolved_globals(after[path])
        baseline = {(d["scope"], d["name"]) for d in old}
        introduced = [d for d in new if (d["scope"], d["name"]) not in baseline]
        files.append(
            {
                "path": path,
                "before_sha256": sha_text(before[path]),
                "after_sha256": sha_text(after[path]),
                "baseline_findings": old,
                "derived_findings": new,
                "introduced_findings": introduced,
                "baseline_dynamic_namespace": old_dynamic,
                "derived_dynamic_namespace": new_dynamic,
            }
        )
    return {
        "checker": "lexical_global_bindings_v1",
        "files": files,
        "passed": not any(f["introduced_findings"] for f in files),
        "scope": "Changed Python files; new unresolved global names per lexical scope",
        "limitations": [
            "No flow, local-before-assignment, import availability or attribute analysis",
            "An existing same-name finding within the same scope does not count occurrences",
            "Dynamic namespaces can supply names; new unresolved references still require a hold",
            "Baseline findings remain provenance, not validated correctness",
        ],
        "source_executed": False,
    }
