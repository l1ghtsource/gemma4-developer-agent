import argparse
import ast
import json
import subprocess
from pathlib import Path
from typing import Any

type Function = ast.FunctionDef | ast.AsyncFunctionDef

NOTICE = (
    "Static candidates, not an executed failure or a complete call graph. Only undecorated "
    "module functions and conservative same-module/explicit-import bindings are compared. "
    "Methods, re-exports, star imports, shadowed names, dynamic dispatch and argument unpacking "
    "may be unresolved. Inspect the actual caller and issue before correcting anything. "
    "An empty report does not prove compatibility. Source is never imported or modified."
)


def implementation_file(name: str) -> bool:
    path = Path(name)
    return path.suffix == ".py" and not (
        {"test", "tests"} & set(path.parts)
        or any(part.startswith(".") for part in path.parts)
        or path.name.startswith(("test_", ".adk_exec_"))
        or path.name.endswith("_test.py")
        or path.name in {"conftest.py", "setup.py"}
    )


def module_name(name: str) -> str | None:
    parts = list(Path(name).with_suffix("").parts)
    if parts and parts[0] == "src":
        parts.pop(0)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts and all(p.isidentifier() for p in parts) else None


def functions(tree: ast.Module) -> dict[str, Function]:
    candidates: dict[str, list[Function]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            candidates.setdefault(node.name, []).append(node)
    return {name: nodes[0] for name, nodes in candidates.items() if len(nodes) == 1}


def binding_errors(arguments: ast.arguments, call: ast.Call) -> list[str] | None:
    """Compare literal argument binding without evaluating defaults or call expressions."""
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        keyword.arg is None for keyword in call.keywords
    ):
        return None
    positional = [arg.arg for arg in arguments.posonlyargs + arguments.args]
    keyword_names = [arg.arg for arg in arguments.args + arguments.kwonlyargs]
    supplied = {keyword.arg for keyword in call.keywords}
    bound = set(positional[: len(call.args)])
    errors = []
    if len(call.args) > len(positional) and arguments.vararg is None:
        errors.append("too many positional arguments")
    for name in supplied:
        if name not in keyword_names and arguments.kwarg is None:
            errors.append("unexpected keyword: " + str(name))
        elif name in bound and name in keyword_names:
            errors.append("duplicate argument: " + str(name))
    required = positional[: len(positional) - len(arguments.defaults)]
    positional_only = {arg.arg for arg in arguments.posonlyargs}
    for name in required:
        if name not in bound and (name not in supplied or name in positional_only):
            errors.append("missing argument: " + name)
    for arg, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
        if default is None and arg.arg not in supplied:
            errors.append("missing keyword-only argument: " + arg.arg)
    return sorted(errors)


def import_bindings(tree: ast.Module, module: str, *, package: bool) -> dict[str, str]:
    bindings = {}
    parent = module.split(".") if package else module.split(".")[:-1]
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bindings[alias.asname or alias.name.split(".")[0]] = (
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ""
            if node.level:
                if node.level > len(parent):
                    continue
                prefix = ".".join(
                    parent[: len(parent) - node.level + 1] + ([prefix] if prefix else [])
                )
            for alias in node.names:
                if alias.name != "*":
                    bindings[alias.asname or alias.name] = ".".join(
                        part for part in (prefix, alias.name) if part
                    )
    return bindings


def shadowed_names(tree: ast.Module) -> set[str]:
    """Conservatively skip a name even if its shadowing belongs to a different scope."""
    top_definitions = {id(node) for node in tree.body}
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif (
            isinstance(node, ast.ExceptHandler)
            or (
                isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                and id(node) not in top_definitions
            )
        ) and (shadow_name := node.name) is not None:
            names.add(shadow_name)
    return names


def target_name(
    call: ast.Call, module: str, bindings: dict[str, str], shadowed: set[str], *, star: bool
) -> str | None:
    parts = []
    node = call.func
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id in shadowed:
        return None
    if node.id in bindings:
        return ".".join([bindings[node.id], *reversed(parts)])
    if not parts and not star:
        return module + "." + node.id
    return None


def _git(root: Path, arguments: list[str]) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=root, text=True, stderr=subprocess.PIPE, timeout=8
    )


def audit_callers(root: Path) -> dict[str, Any]:
    """Inspect current calls against changed HEAD/current module-function signatures."""
    root = root.resolve()
    names = [
        name
        for name in _git(root, ["ls-files", "-z", "--", "*.py"]).split("\0")
        if name and implementation_file(name)
    ]
    changed_names = [
        name
        for name in _git(root, ["diff", "HEAD", "--name-only", "-z", "--", "*.py"]).split("\0")
        if name and implementation_file(name)
    ]
    if not 1 <= len(changed_names) <= 8:
        return {
            "status": "unsupported",
            "reason": "Requires 1-8 changed Python source files",
            "notice": NOTICE,
        }
    modules: dict[str, list[str]] = {}
    for name in set(names + changed_names):
        if module := module_name(name):
            modules.setdefault(module, []).append(name)
    changes: dict[str, tuple[Function, Function | None]] = {}
    records = []
    skipped = []
    for name in changed_names:
        module = module_name(name)
        path = (root / name).resolve()
        if not module or len(modules.get(module, [])) != 1 or not path.is_relative_to(root):
            skipped.append({"path": name, "reason": "ambiguous module or escaped path"})
            continue
        if not path.is_file() or path.stat().st_size > 500_000:
            skipped.append({"path": name, "reason": "deleted or oversized source"})
            continue
        try:
            before = functions(ast.parse(_git(root, ["show", "HEAD:" + name])))
            after_tree = ast.parse(path.read_text())
            after = functions(after_tree)
        except (subprocess.CalledProcessError, SyntaxError, UnicodeError):
            skipped.append({"path": name, "reason": "missing baseline or unparseable source"})
            continue
        for function, old in before.items():
            new = after.get(function)
            if new is None and (
                function in import_bindings(after_tree, module, package=path.name == "__init__.py")
                or any(
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
                    and node.name == function
                    for node in ast.walk(after_tree)
                )
            ):
                continue
            if old.decorator_list or (new and new.decorator_list):
                continue
            if new and ast.dump(old.args) == ast.dump(new.args):
                continue
            target = module + "." + function
            changes[target] = (old, new)
            records.append(
                {
                    "path": name,
                    "target": target,
                    "before": ast.unparse(old.args)[:250],
                    "after": ast.unparse(new.args)[:250] if new else None,
                }
            )
    findings = []
    scanned = total = 0
    truncated = False
    for name in sorted(names):
        if not changes:
            break
        path = (root / name).resolve()
        module = module_name(name)
        if not module or not path.is_relative_to(root) or not path.is_file():
            continue
        size = path.stat().st_size
        if size > 500_000:
            continue
        if scanned >= 5000 or total + size > 16_000_000:
            truncated = True
            break
        total += size
        scanned += 1
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeError):
            skipped.append({"path": name, "reason": "unparseable caller source"})
            continue
        bindings = import_bindings(tree, module, package=Path(name).name == "__init__.py")
        shadowed = shadowed_names(tree)
        shadowed.update(
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and node.name in bindings
        )
        star = any(
            isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)
            for node in tree.body
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            target = target_name(node, module, bindings, shadowed, star=star)
            if target not in changes:
                continue
            old, new = changes[target]
            if binding_errors(old.args, node) != []:
                continue
            errors = binding_errors(new.args, node) if new else ["removed function reference"]
            if errors:
                findings.append(
                    {
                        "path": name,
                        "line": node.lineno,
                        "target": target,
                        "errors": errors,
                        "call": ast.unparse(node)[:180],
                    }
                )
    report: dict[str, Any] = {
        "status": "static_call_mismatch_candidates" if findings else "inconclusive",
        "signature_changes": records[:6],
        "findings": findings[:6],
        "total_signature_changes": len(records),
        "total_findings": len(findings),
        "files_scanned": scanned,
        "scan_truncated": truncated,
        "skipped": skipped[:3],
        "total_skipped": len(skipped),
        "omitted_signature_changes": max(0, len(records) - 6),
        "omitted_findings": max(0, len(findings) - 6),
        "notice": NOTICE,
    }
    while len(json.dumps(report, ensure_ascii=False).encode()) > 4500:
        if report["signature_changes"]:
            report["signature_changes"].pop()
        elif report["findings"]:
            report["findings"].pop()
        elif report["skipped"]:
            report["skipped"].pop()
        else:
            break
        report["omitted_signature_changes"] = len(records) - len(report["signature_changes"])
        report["omitted_findings"] = len(findings) - len(report["findings"])
    return report


def main(root: Path) -> None:
    parser = argparse.ArgumentParser(description="Read-only changed-signature/caller diagnostics.")
    parser.parse_args()
    try:
        report = audit_callers(root)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        report = {"status": "error", "error": str(error)[:500], "notice": NOTICE}
    print(json.dumps(report, ensure_ascii=False))
