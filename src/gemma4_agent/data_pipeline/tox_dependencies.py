import configparser
import posixpath
import re
from collections.abc import Mapping
from pathlib import PurePosixPath


def expand_environments(value: str) -> list[str]:
    result = []
    pending = re.findall(r"(?:[^\s,{}]|\{[^{}]+\})+", value)
    while pending:
        if len(pending) + len(result) > 1024:
            raise ValueError("Tox environment matrix exceeds 1024 entries")
        name = pending.pop(0)
        match = re.search(r"\{([^{}]+)\}", name)
        if match:
            pending[0:0] = [
                name[: match.start()] + part + name[match.end() :] for part in match[1].split(",")
            ]
        else:
            result.append(name)
    return result


def selected_lines(value: str, factors: set[str]) -> list[str]:
    result = []
    for line in value.splitlines():
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        if not line or line.startswith("#"):
            continue
        condition = re.match(r"^([\w.!{},\s-]+):\s*(.*)$", line)
        if (
            condition
            and condition[1] not in {"https", "http", "git"}
            and condition[1].count("{") == condition[1].count("}")
        ):
            if not any(
                all(
                    (factor[1:] not in factors) if factor.startswith("!") else factor in factors
                    for factor in group.strip().split("-")
                )
                for group in expand_environments(condition[1])
            ):
                continue
            line = condition[2]
        result.append(line)
    return result


def tox_test_requirements(
    text: str,
    texts: Mapping[str, str],
    root: PurePosixPath,
    python_version: str,
    *,
    project_name: str | None = None,
) -> list[tuple[str, list[str]]]:
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(text)
    if not config.has_section("testenv"):
        return []
    declared_names = config.get(
        "tox", "envlist", fallback=config.get("tox", "env_list", fallback="")
    )
    names = expand_environments(
        "\n".join(line.split("#", 1)[0] for line in declared_names.splitlines())
    )
    names = names or ["py" + python_version.replace(".", "")]
    target = "py" + python_version.replace(".", "")
    results = []
    seen: set[tuple[str, ...]] = set()
    names.reverse()
    ordered = sorted(
        names,
        key=lambda name: any(
            part.endswith(("master", "main", "nightly")) for part in name.split("-")
        ),
    )
    for name in ordered:
        factors = set(name.split("-"))
        if factors & {"win", "windows", "win32", "macos", "darwin", "osx"} or any(
            factor.startswith("pypy") for factor in factors
        ):
            continue
        versions = {factor for factor in factors if re.fullmatch(r"py\d+", factor)}
        if versions and target not in versions:
            continue
        if name.lower() in {
            "lint",
            "docs",
            "doc",
            "report",
            "typing",
            "typecheck",
            "format",
            "coverage",
            "pre-commit",
        }:
            continue
        section = "testenv:" + name if config.has_section("testenv:" + name) else "testenv"
        commands = config.get(
            section, "commands", fallback=config.get("testenv", "commands", fallback="")
        )
        if (
            not versions
            and not re.search(r"\bpytest\b|\bdjango test\b", commands)
            and name not in {"test", "tests", "unit", "pytest"}
        ):
            continue
        dependencies = config.get(
            section, "deps", fallback=config.get("testenv", "deps", fallback="")
        )
        extras = ",".join(
            selected_lines(
                config.get(
                    section, "extras", fallback=config.get("testenv", "extras", fallback="")
                ),
                factors,
            )
        )
        if extras:
            if not project_name or not re.fullmatch(r"[\w.,\s-]+", extras):
                raise ValueError("Tox extras require explicit base project metadata")
            dependencies += (
                "\n" + project_name + "[" + ",".join(extras.replace(",", " ").split()) + "]"
            )
        for _ in range(16):
            replaced = re.sub(
                r"\{\[([^]]+)\]([\w-]+)\}",
                lambda match: config.get(match[1], match[2]),
                dependencies,
            )
            if replaced == dependencies:
                break
            dependencies = replaced
        else:
            raise ValueError("Cyclic Tox dependency substitution")
        pending = [(line, root, frozenset()) for line in selected_lines(dependencies, factors)]
        requirements = []
        while pending:
            line, parent, ancestors = pending.pop()
            line = line.replace("{toxinidir}", str(root)).replace("{tox_root}", str(root))
            reference = re.fullmatch(r"(?:-r\s*|--requirement(?:=|\s+))(.+)", line)
            if reference:
                raw = PurePosixPath(reference[1].strip())
                if raw.is_absolute():
                    raise ValueError(f"Missing or unsafe Tox requirement file: {raw}")
                path = raw if reference[1].startswith(str(root) + "/") else parent / raw
                path = PurePosixPath(posixpath.normpath(str(path)))
                if path.is_absolute() or ".." in path.parts or str(path) not in texts:
                    raise ValueError(f"Missing or unsafe Tox requirement file: {path}")
                if str(path) in ancestors:
                    raise ValueError("Cyclic Tox requirement files")
                pending.extend(
                    (item, path.parent, ancestors | {str(path)})
                    for item in selected_lines(texts[str(path)], factors)
                )
                continue
            if line in {".", "-e .", "--editable ."}:
                continue
            editable = re.fullmatch(r"(?:-e\s*|--editable\s+)?\.(\[[\w.,-]+\])", line)
            if editable:
                if not project_name:
                    raise ValueError("Tox editable extras require the base project identity")
                requirements.append(project_name + editable[1])
                continue
            if "{" in line or "}" in line:
                raise ValueError("Tox dependency requires an explicit variable profile")
            if line.startswith("-"):
                raise ValueError(f"Unsupported Tox dependency option: {line}")
            requirements.append(line)
        key = tuple(sorted(set(requirements)))
        if key not in seen:
            results.append((name, list(key)))
            seen.add(key)
    return results
