import configparser
import json
import posixpath
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from math import prod
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

from packaging.markers import Marker
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from gemma4_agent.data_pipeline.models import Candidate, sha256
from gemma4_agent.data_pipeline.setup_metadata import setup_keywords
from gemma4_agent.data_pipeline.snapshot_metadata import snapshot_metadata
from gemma4_agent.data_pipeline.tox_dependencies import tox_test_requirements

TEST_GROUPS = {"test", "tests", "testing", "dev", "development"}
SOURCE_HOSTS = {
    "github.com",
    "gitlab.com",
    "tzrec.oss-accelerate.aliyuncs.com",
    "feature-store-py.oss-accelerate.aliyuncs.com",
    "data.dgl.ai",
    "storage.googleapis.com",
    "codeload.github.com",
    "files.pythonhosted.org",
    "download.pytorch.org",
    "download-r2.pytorch.org",
}
SKIP_TOOLS = {
    "black",
    "ruff",
    "flake8",
    "isort",
    "mypy",
    "pyright",
    "ty",
    "pre-commit",
    "sphinx",
    "sphinx-rtd-theme",
    "sphinx-autodoc-typehints",
    "twine",
    "tox",
    "pip-tools",
    "pip-compile-multi",
    "bandit",
    "mkdocs",
    "mkdocs-material",
}


@dataclass
class EnvironmentPlan:
    requirements: list[str]
    pytest_args: list[str]
    metadata_hashes: dict[str, str]
    warnings: list[str]
    base_pytest_args: list[str] = field(default_factory=list)
    install_paths: list[str] = field(default_factory=lambda: ["."])
    requires_python: list[str] = field(default_factory=list)
    dependency_branches: int = 1
    fallback_requirements: list[str] = field(default_factory=list)

    def key(self) -> str:
        return sha256(json.dumps(self.requirements))


@dataclass
class PoetryBranches:
    selection: int = 0
    counts: dict[str, int] = field(default_factory=dict)

    def choose(self, key: str, versions: list[str]) -> str:
        stride = 1
        for previous, count in self.counts.items():
            if previous == key:
                break
            stride *= count
        self.counts[key] = len(versions)
        if prod(self.counts.values()) > 64:
            raise ValueError(
                "Poetry alternatives exceed 64 combinations; explicit profile required"
            )
        return versions[self.selection // stride % len(versions)].strip()


def expand_project_extras(
    requirements: list[str], projects: dict[str, dict[str, list[str]]]
) -> list[str]:
    result = []
    pending = [(value, frozenset()) for value in requirements]
    while pending:
        value, ancestors = pending.pop()
        try:
            requirement = Requirement(value)
        except InvalidRequirement:
            result.append(value)
            continue
        name = canonicalize_name(requirement.name)
        if name not in projects:
            result.append(value)
            continue
        for extra in sorted(requirement.extras):
            key = (name, canonicalize_name(extra))
            if key in ancestors:
                continue
            for declaration in projects[name].get(key[1], []):
                child = Requirement(declaration)
                if requirement.marker:
                    child.marker = Marker(
                        f"({child.marker}) and ({requirement.marker})"
                        if child.marker
                        else str(requirement.marker)
                    )
                pending.append((str(child), ancestors | {key}))
    return result


def test_group_requirements(groups: Mapping[str, list[Any]]) -> list[str]:
    normalized: dict[str, list[Any]] = {
        canonicalize_name(name): values for name, values in groups.items()
    }

    def expand(name: str, ancestors: frozenset[str]) -> list[str]:
        if name in ancestors:
            raise ValueError(f"Cyclic dependency group: {name}")
        if name not in normalized:
            raise ValueError(f"Missing dependency group: {name}")
        result = []
        for value in normalized[name]:
            if isinstance(value, str):
                result.append(value)
            elif (
                isinstance(value, dict)
                and set(value) == {"include-group"}
                and isinstance(value["include-group"], str)
            ):
                result.extend(expand(canonicalize_name(value["include-group"]), ancestors | {name}))
            else:
                raise ValueError(f"Unsupported dependency group entry: {name}")
        return result

    return [
        value for name in normalized if name in TEST_GROUPS for value in expand(name, frozenset())
    ]


def clean_requirement(value: str, *, required_tools: set[str] | None = None) -> str:
    value = value.strip()
    value = value.replace("git+git://github.com/", "git+https://github.com/")
    value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
    if value.startswith("--find-links="):
        url = urlparse(value.split("=", 1)[1])
        if url.scheme != "https" or url.hostname not in SOURCE_HOSTS:
            raise ValueError("Dependency wheel index requires an approved HTTPS host")
        return value
    if " @ " in value:
        value = re.sub(r"(?<=\S);\s+(?=\w+\s*(?:[<>=!~]|in |not in ))", " ; ", value)
    else:
        declaration, separator, marker = value.partition(";")
        declaration = re.sub(r"^([A-Za-z0-9._-]+)\s+(\d+(?:\.\d+)+)$", r"\1==\2", declaration)
        value = declaration + separator + marker
        match = re.fullmatch(r"([A-Za-z0-9._-]+(?:\[[^]]+\])?)\s*([<>=!~].*)", declaration)
        if match:
            spec = re.sub(r"(?<=[0-9*])\s*(?=[<>=!~])", ",", match[2])
            spec = re.sub(r"([<>]=?)(\d+(?:\.\d+)*)\.\*", ordered_wildcard, spec)
            value = match[1] + spec + (separator + marker if separator and marker.strip() else "")
    if value.startswith("-e "):
        value = value[3:].strip()
    if value.startswith(("git+https://", "https://")):
        if urlparse(value.removeprefix("git+")).hostname not in SOURCE_HOSTS:
            raise ValueError("Dependency URL requires an approved isolated source build")
        return value
    if value.startswith("./"):
        path = PurePosixPath(value)
        if ".." in path.parts:
            raise ValueError("Unsafe local source dependency")
        return value
    try:
        requirement = Requirement(value)
    except InvalidRequirement as error:
        raise ValueError(f"Unsupported dependency declaration: {value[:120]}") from error
    if requirement.url:
        url = urlparse(requirement.url.removeprefix("git+"))
        local = (
            url.scheme == "file"
            and not url.netloc
            and url.path.startswith("/tmp/repository/")
            and ".." not in PurePosixPath(unquote(url.path)).parts
        )
        if not local and (url.scheme != "https" or url.hostname not in SOURCE_HOSTS):
            raise ValueError(f"Dependency URL requires isolated source build: {requirement.name}")
    if canonicalize_name(requirement.name) in SKIP_TOOLS and canonicalize_name(
        requirement.name
    ) not in (required_tools or set()):
        return ""
    return str(requirement)


def ordered_wildcard(match: re.Match[str]) -> str:
    operator, version = match.groups()
    if operator in {">=", "<"}:
        return operator + version
    parts = [int(part) for part in version.split(".")]
    parts[-1] += 1
    return ("<" if operator == "<=" else ">=") + ".".join(map(str, parts))


def requirement_lines(text: str) -> list[str]:
    logical = re.sub(r"\\\s*\n", " ", text)
    result = []
    for line in logical.splitlines():
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"\s+--hash(?:=|\s+)sha256:[0-9a-fA-F]{64}(?=\s|$)", "", line)
        line = re.sub(r"\s+--(?:no-binary|only-binary)(?:=|\s+)\S+", "", line)
        result.append(line.strip())
    return result


def setup_requirements(text: str, *, fields: set[str] | None = None) -> list[str]:
    result = []
    for keywords in setup_keywords(text):
        for name, value in keywords.items():
            if name not in {
                "install_requires",
                "setup_requires",
                "tests_require",
                "extras_require",
            }:
                continue
            if fields is not None and name not in fields:
                continue
            if isinstance(value, dict):
                value = [
                    item
                    for group, items in value.items()
                    if group in TEST_GROUPS and isinstance(items, (list, tuple))
                    for item in items
                ]
            if isinstance(value, (list, tuple)):
                result.extend(item for item in value if isinstance(item, str))
    return result


def setup_identity(text: str) -> tuple[str | None, str | None]:
    for keywords in setup_keywords(text):
        name, version = keywords.get("name"), keywords.get("python_requires")
        return name if isinstance(name, str) else None, version if isinstance(
            version, str
        ) else None
    return None, None


def poetry_requirement(name: str, declaration: str | dict[str, object]) -> str:
    if name.lower() == "python":
        return ""
    if not isinstance(declaration, (str, dict)):
        raise ValueError("Conditional Poetry dependency needs an explicit environment profile")
    value = declaration if isinstance(declaration, str) else declaration.get("version", "*")
    if not isinstance(value, str):
        raise ValueError("Unsupported Poetry version declaration")
    if "||" in value:
        value = poetry_version_union(value)
    extras = declaration.get("extras", []) if isinstance(declaration, dict) else []
    if not isinstance(extras, list):
        raise ValueError("Poetry extras must be a list")
    package = name + ("[" + ",".join(str(extra) for extra in extras) + "]" if extras else "")
    if isinstance(declaration, dict) and any(k in declaration for k in {"git", "path", "url"}):
        if "git" in declaration:
            source = "git+" + str(declaration["git"])
            ref = next((declaration[k] for k in ["rev", "tag", "branch"] if k in declaration), None)
            if ref:
                source += "@" + str(ref)
            if declaration.get("subdirectory"):
                source += "#subdirectory=" + str(declaration["subdirectory"])
        elif "url" in declaration:
            source = str(declaration["url"])
        else:
            path = PurePosixPath(str(declaration["path"]))
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe local source dependency")
            source = "file:///tmp/repository/" + str(path)
        return clean_requirement(
            package + " @ " + source + " " + poetry_markers(declaration),
            required_tools={canonicalize_name(name)},
        )
    clauses = []
    for clause in value.split(","):
        clause = clause.strip()
        if clause == "*":
            continue
        if clause.startswith(("^", "~")) and not clause.startswith("~="):
            lower = Version(clause[1:]).public
            parts = list(Version(lower).release)
            if clause[0] == "^":
                index = next((i for i, part in enumerate(parts) if part), len(parts) - 1)
            else:
                index = max(0, len(parts) - 2)
            upper = parts[: index + 1]
            upper[index] += 1
            clauses.extend([f">={lower}", f"<{'.'.join(str(p) for p in upper)}"])
        else:
            if clause.startswith("=") and not clause.startswith("=="):
                clause = "=" + clause
            clauses.append(("==" if clause[0].isdigit() else "") + clause)
    result = package + ",".join(clauses)
    if isinstance(declaration, dict):
        result += poetry_markers(declaration)
    return result


def poetry_version_union(value: str) -> str:
    intervals = []
    for branch in value.split("||"):
        specs = Requirement(poetry_requirement("interval", branch.strip())).specifier
        lower = [spec for spec in specs if spec.operator in {">", ">="}]
        upper = [spec for spec in specs if spec.operator in {"<", "<="}]
        if len(specs) != 2 or len(lower) != 1 or len(upper) != 1:
            raise ValueError("Poetry disjunction needs an explicit dependency profile")
        intervals.append((Version(lower[0].version), lower[0], Version(upper[0].version), upper[0]))
    intervals.sort(key=lambda interval: (interval[0], interval[1].operator == ">"))
    _low, lower, high, upper = intervals[0]
    for next_low, next_lower, next_high, next_upper in intervals[1:]:
        if next_low > high:
            raise ValueError("Disjoint Poetry ranges need an explicit dependency profile")
        if next_low == high and upper.operator == "<" and next_lower.operator == ">":
            raise ValueError("Poetry ranges with an excluded boundary need an explicit profile")
        if next_high > high or (next_high == high and next_upper.operator == "<="):
            high, upper = next_high, next_upper
    return ",".join([str(lower), str(upper)])


def poetry_markers(declaration: dict[str, object]) -> str:
    markers = []
    if declaration.get("markers"):
        markers.append(str(declaration["markers"]))
    if declaration.get("platform"):
        markers.append(f'sys_platform == "{declaration["platform"]}"')
    if declaration.get("python"):
        branches = []
        for branch in str(declaration["python"]).split("||"):
            spec = Requirement(poetry_requirement("python-target", branch.strip())).specifier
            branches.append(
                " and ".join(f'python_full_version {s.operator} "{s.version}"' for s in spec)
            )
        markers.append(" or ".join(f"({branch})" for branch in branches))
    return "; " + " and ".join(f"({marker})" for marker in markers) if markers else ""


def poetry_requirements(
    name: str,
    declaration: object,
    *,
    root: PurePosixPath | None = None,
    include_tools: bool = False,
    branches: PoetryBranches | None = None,
) -> list[str]:
    root = root or PurePosixPath(".")
    if (
        name.lower().replace("_", "-") in SKIP_TOOLS and not include_tools
    ) or name.lower() == "python":
        return []
    variants = declaration if isinstance(declaration, list) else [declaration]
    result = []
    for index, variant in enumerate(variants):
        if not isinstance(variant, (str, dict)):
            raise ValueError(f"Unsupported Poetry dependency: {name}")
        if isinstance(variant, dict) and variant.get("optional"):
            continue
        if isinstance(variant, dict) and "path" in variant:
            path = posixpath.normpath(str(root / str(variant["path"])))
            if path == ".." or path.startswith(("../", "/")):
                raise ValueError("Local Poetry dependency escapes the base snapshot")
            variant = {**variant, "path": path}
        version = variant if isinstance(variant, str) else variant.get("version", "*")
        if branches is not None and isinstance(version, str) and "||" in version:
            selected = branches.choose(f"{root}:{name}:{index}:{version}", version.split("||"))
            variant = selected if isinstance(variant, str) else {**variant, "version": selected}
        requirement = poetry_requirement(name, variant)
        if requirement:
            result.append(requirement)
    return result


def metadata_requirements(value: str, texts: Mapping[str, str], root: PurePosixPath) -> list[str]:
    if value.strip().startswith("file:"):
        result = []
        for filename in value.strip()[5:].split(","):
            path = root / filename.strip()
            if path.is_absolute() or ".." in path.parts or str(path) not in texts:
                raise ValueError(f"Missing dependency metadata file: {path}")
            result.extend(requirement_lines(texts[str(path)]))
        return result
    lines = []
    for line in requirement_lines(value):
        parts = line.split(";")
        try:
            for part in parts:
                Requirement(part.strip())
        except InvalidRequirement:
            lines.append(line)
        else:
            lines.extend(part.strip() for part in parts)
    return lines


def workspace_dependency_roots(
    projects: Mapping[str, dict[str, Any]],
    selected: set[PurePosixPath],
    python_version: str,
) -> set[PurePosixPath]:
    result = set(selected)
    pending = list(selected)
    while pending:
        root = pending.pop()
        project = projects.get(str(root / "pyproject.toml"), {})
        owner = next(
            (
                parent
                for parent in [root, *root.parents]
                if "workspace"
                in projects.get(str(parent / "pyproject.toml"), {}).get("tool", {}).get("uv", {})
            ),
            None,
        )
        if owner is None:
            continue
        uv = projects[str(owner / "pyproject.toml")]["tool"]["uv"]
        workspace = uv["workspace"]
        sources = {
            **uv.get("sources", {}),
            **project.get("tool", {}).get("uv", {}).get("sources", {}),
        }
        declarations = list(project.get("project", {}).get("dependencies", []))
        for name, values in project.get("project", {}).get("optional-dependencies", {}).items():
            if name.lower() in TEST_GROUPS:
                declarations.extend(values)
        declarations.extend(test_group_requirements(project.get("dependency-groups", {})))
        for value in declarations:
            requirement = Requirement(value)
            source = sources.get(requirement.name, sources.get(canonicalize_name(requirement.name)))
            if not isinstance(source, dict) or source.get("workspace") is not True:
                continue
            if requirement.marker and not requirement.marker.evaluate(
                {
                    "sys_platform": "linux",
                    "platform_system": "Linux",
                    "platform_machine": "x86_64",
                    "python_version": python_version,
                    "python_full_version": python_version + ".0",
                }
            ):
                continue
            matches = []
            for path, metadata in projects.items():
                member = PurePosixPath(path).parent
                name = metadata.get("project", {}).get("name")
                if not name or canonicalize_name(name) != canonicalize_name(requirement.name):
                    continue
                if not member.is_relative_to(owner):
                    continue
                relative = str(member.relative_to(owner))
                if member != owner and (
                    not any(
                        fnmatchcase(relative, pattern) for pattern in workspace.get("members", [])
                    )
                    or any(
                        fnmatchcase(relative, pattern) for pattern in workspace.get("exclude", [])
                    )
                ):
                    continue
                matches.append(member)
            if len(matches) != 1:
                raise ValueError(
                    f"Workspace dependency requires one base package: {requirement.name}"
                )
            member = matches[0]
            if member not in result:
                result.add(member)
                pending.append(member)
    return result


def infer_environment(
    snapshot: Path,
    candidate: Candidate,
    *,
    python_version: str = "3.12",
    dependency_branch: int = 0,
    metadata_cache: Path | None = None,
) -> EnvironmentPlan:
    branches = PoetryBranches(dependency_branch)
    texts, existing_tests = snapshot_metadata(snapshot, candidate.snapshot_sha256, metadata_cache)
    test_roots = set()
    for path in candidate.test_paths:
        parts = PurePosixPath(path).parts
        if not path.endswith(".py"):
            continue
        root = next(
            (i for i, part in enumerate(parts) if part in {"tests", "test", "testing"}), None
        )
        test_roots.add(str(PurePosixPath(path).parent) if root is not None else path)
    parsed_projects = {}
    invalid_projects = []
    for name, text in texts.items():
        if PurePosixPath(name).name != "pyproject.toml":
            continue
        try:
            parsed_projects[name] = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            # Malformed pyprojects can be deliberate test fixtures in other packages.
            invalid_projects.append(name)
    package_roots = {
        PurePosixPath(name).parent
        for name in texts
        if PurePosixPath(name).name == "setup.py"
        or (
            name in parsed_projects
            and (
                any(key in parsed_projects[name] for key in {"project", "build-system"})
                or "poetry" in parsed_projects[name].get("tool", {})
            )
        )
    }
    selected_roots: set[PurePosixPath] = set()
    for name in [*candidate.test_paths, *candidate.production_paths]:
        parents = PurePosixPath(name).parents
        nearest = next((parent for parent in parents if parent in package_roots), None)
        if nearest is not None:
            selected_roots.add(nearest)
    if not selected_roots and PurePosixPath(".") in package_roots:
        selected_roots.add(PurePosixPath("."))
    if not selected_roots and len(package_roots) == 1:
        selected_roots = package_roots
    selected_roots = workspace_dependency_roots(parsed_projects, selected_roots, python_version)
    if selected_roots:
        texts = {
            name: text
            for name, text in texts.items()
            if any(PurePosixPath(name).is_relative_to(root) for root in selected_roots)
            and not any(
                PurePosixPath(name).is_relative_to(root)
                for root in package_roots - selected_roots
                if root != PurePosixPath(".")
            )
        }
    requirements: list[str] = []
    mandatory: list[str] = []
    requires_python: list[str] = []
    project_names: set[str] = set()
    project_extras: dict[str, dict[str, list[str]]] = {}
    warnings = [f"invalid_pyproject_fixture:{name}" for name in invalid_projects]
    workflows = "\n".join(
        text
        for name, text in texts.items()
        if PurePosixPath(name).parent == PurePosixPath(".github/workflows")
    )
    ci_requirements = set(
        re.findall(r"(?:-r|--requirement)\s+[\"']?(\.devcontainer/[\w./-]+)", workflows)
    )
    pending_requirements = list(ci_requirements)
    while pending_requirements:
        name = pending_requirements.pop()
        for line in requirement_lines(texts.get(name, "")):
            match = re.fullmatch(r"(?:-r|--requirement)\s+([\w./-]+)", line)
            if match:
                target = posixpath.normpath(str(PurePosixPath(name).parent / match[1]))
                if (
                    target in texts
                    and target not in ci_requirements
                    and not target.startswith(("/", "../"))
                ):
                    ci_requirements.add(target)
                    pending_requirements.append(target)
    python_declarations = [texts.get(".python-version", "").strip()]
    if ".devcontainer/Dockerfile" in workflows:
        python_declarations.extend(
            re.findall(
                r"(?im)^FROM\s+python:(\d+\.\d+)(?:[.\w-]*)",
                texts.get(".devcontainer/Dockerfile", ""),
            )
        )
    for declaration in python_declarations:
        if re.fullmatch(r"3\.\d+(?:\.\d+)?", declaration):
            requires_python.append("==" + ".".join(declaration.split(".")[:2]) + ".*")
            warnings.append("python_runtime_from_base_development_config")
    for root in sorted(selected_roots or {PurePosixPath(".")}, key=str):
        metadata_texts = {
            filename: texts[str(root / filename)]
            for filename in ("pyproject.toml", "setup.py", "setup.cfg")
            if str(root / filename) in texts
        }
        if "pyproject.toml" in metadata_texts:
            metadata = tomllib.loads(metadata_texts["pyproject.toml"])
            requirements.extend(metadata.get("build-system", {}).get("requires", []))
            mandatory.extend(metadata.get("build-system", {}).get("requires", []))
            if metadata.get("build-system", {}).get("build-backend") == "hatchling.build":
                requirements.append("editables==0.5")
            project = metadata.get("project", {})
            if project.get("requires-python"):
                requires_python.append(str(project["requires-python"]))
            if project.get("name"):
                project_names.add(str(project["name"]).lower().replace("_", "-"))
                project_extras[canonicalize_name(project["name"])] = {
                    canonicalize_name(group): items
                    for group, items in project.get("optional-dependencies", {}).items()
                }
            requirements.extend(project.get("dependencies", []))
            mandatory.extend(project.get("dependencies", []))
            for group, items in project.get("optional-dependencies", {}).items():
                if group.lower() in TEST_GROUPS:
                    requirements.extend(items)
            requirements.extend(test_group_requirements(metadata.get("dependency-groups", {})))
            poetry = metadata.get("tool", {}).get("poetry", {})
            if poetry:
                if "python" in poetry.get("dependencies", {}):
                    declaration = poetry["dependencies"]["python"]
                    if isinstance(declaration, str):
                        requires_python.append(
                            " || ".join(
                                str(
                                    Requirement(
                                        poetry_requirement("python-target", branch.strip())
                                    ).specifier
                                )
                                for branch in declaration.split("||")
                            )
                        )
                if poetry.get("name"):
                    project_names.add(str(poetry["name"]).lower().replace("_", "-"))
                requirements.extend(
                    requirement
                    for name, value in poetry.get("dependencies", {}).items()
                    for requirement in poetry_requirements(
                        name, value, root=root, include_tools=True, branches=branches
                    )
                )
                mandatory.extend(
                    requirement
                    for name, value in poetry.get("dependencies", {}).items()
                    for requirement in poetry_requirements(
                        name, value, root=root, include_tools=True, branches=branches
                    )
                )
                requirements.extend(
                    requirement
                    for name, value in poetry.get("dev-dependencies", {}).items()
                    for requirement in poetry_requirements(
                        name, value, root=root, branches=branches
                    )
                )
                for name, group in poetry.get("group", {}).items():
                    if name in TEST_GROUPS:
                        requirements.extend(
                            requirement
                            for dep, value in group.get("dependencies", {}).items()
                            for requirement in poetry_requirements(
                                dep, value, root=root, branches=branches
                            )
                        )
        if "setup.py" in metadata_texts:
            requirements.extend(setup_requirements(metadata_texts["setup.py"]))
            mandatory.extend(
                setup_requirements(
                    metadata_texts["setup.py"], fields={"install_requires", "setup_requires"}
                )
            )
            project_name, python_spec = setup_identity(metadata_texts["setup.py"])
            if project_name:
                project_names.add(project_name.lower().replace("_", "-"))
                for keywords in setup_keywords(metadata_texts["setup.py"]):
                    extras = keywords.get("extras_require")
                    if isinstance(extras, dict):
                        project_extras.setdefault(canonicalize_name(project_name), {}).update(
                            {
                                canonicalize_name(group): items
                                for group, items in extras.items()
                                if isinstance(items, list)
                                and all(isinstance(item, str) for item in items)
                            }
                        )
            if python_spec:
                requires_python.append(python_spec)
        if "setup.cfg" in metadata_texts:
            cfg = configparser.ConfigParser(interpolation=None)
            cfg.read_string(metadata_texts["setup.cfg"])
            if cfg.has_option("metadata", "name"):
                project_names.add(cfg.get("metadata", "name").lower().replace("_", "-"))
            if cfg.has_option("options", "python_requires"):
                requires_python.append(cfg.get("options", "python_requires"))
            for key in ["install_requires", "setup_requires"]:
                declared = metadata_requirements(cfg.get("options", key, fallback=""), texts, root)
                requirements.extend(declared)
                mandatory.extend(declared)
            if cfg.has_section("options.extras_require"):
                for group, value in cfg.items("options.extras_require"):
                    value = re.sub(
                        r"%\(([^)]+)\)s",
                        lambda match, cfg=cfg: cfg.get("options.extras_require", match[1]),
                        value,
                    )
                    declared = metadata_requirements(value, texts, root)
                    project_name = cfg.get("metadata", "name", fallback=None)
                    if project_name:
                        project_extras.setdefault(canonicalize_name(project_name), {})[
                            canonicalize_name(group)
                        ] = declared
                    if group.lower() in TEST_GROUPS:
                        requirements.extend(declared)
    for root in sorted(selected_roots or {PurePosixPath(".")}, key=str):
        tox_path = str(root / "tox.ini")
        if tox_path in texts:
            metadata = parsed_projects.get(str(root / "pyproject.toml"), {})
            project_name = metadata.get("project", {}).get("name") or metadata.get("tool", {}).get(
                "poetry", {}
            ).get("name")
            if not project_name and str(root / "setup.py") in texts:
                project_name, _ = setup_identity(texts[str(root / "setup.py")])
            if not project_name and str(root / "setup.cfg") in texts:
                cfg = configparser.ConfigParser(interpolation=None)
                cfg.read_string(texts[str(root / "setup.cfg")])
                project_name = cfg.get("metadata", "name", fallback=None)
            variants = tox_test_requirements(
                texts[tox_path], texts, root, python_version, project_name=project_name
            )
            if variants:
                selected = branches.choose(
                    "tox:" + str(root), [json.dumps(value) for value in variants]
                )
                environment, dependencies = json.loads(selected)
                requirements.extend(dependencies)
                warnings.append("tox_environment:" + environment)
    for name, text in texts.items():
        path = PurePosixPath(name)
        if path.suffix not in {".txt", ".in"}:
            continue
        scopes = selected_roots or {PurePosixPath(".")}
        if (
            "requirements" in name.lower()
            and name not in ci_requirements
            and not any(
                (relative := path.relative_to(root)).parent == PurePosixPath(".")
                or relative.parts[0] in {"requirements", "tests", "test", "testing"}
                or any(
                    PurePosixPath(changed).is_relative_to(path.parent)
                    for changed in [*candidate.test_paths, *candidate.production_paths]
                )
                for root in scopes
                if path.is_relative_to(root)
            )
        ):
            warnings.append(f"unrelated_requirements:{name}")
            continue
        if re.fullmatch(r"cu\d+", path.stem):
            variants = [
                key
                for key in texts
                if PurePosixPath(key).parent == path.parent
                and re.fullmatch(r"cu\d+", PurePosixPath(key).stem)
            ]
            selected = max(variants, key=lambda key: int(PurePosixPath(key).stem[2:]))
            if name != selected:
                warnings.append(f"alternate_cuda_requirements:{name}")
                continue
        if re.match(r"py3\d+(?:[-_.]|$)", path.stem):
            matching = sorted(
                key
                for key in texts
                if PurePosixPath(key).parent == path.parent
                and re.match(
                    r"py" + python_version.replace(".", "") + r"(?:[-_.]|$)",
                    PurePosixPath(key).stem,
                )
            )
            if not matching or name != matching[-1]:
                continue
        unversioned = path.with_name(re.sub(r"\d+$", "", path.stem) + ".in").as_posix()
        if path.suffix == ".txt" and unversioned in texts:
            continue
        if name.endswith(".txt") and name[:-4] + ".in" in texts:
            continue
        if "requirements" not in name.lower():
            continue
        lowered = name.lower()
        auxiliary = re.search(r"(?:^|[-_.])(docs?|examples?)(?:[-_.]|$)", path.stem.lower())
        if auxiliary and not any(
            auxiliary[1].rstrip("s")
            in {part.rstrip("s") for part in PurePosixPath(changed).parts[:-1]}
            for changed in [*candidate.test_paths, *candidate.production_paths]
        ):
            warnings.append(f"unrelated_auxiliary_requirements:{name}")
            continue
        if any(
            part.lower()
            in {
                "fixtures",
                "fixture",
                "examples",
                "example",
                "templates",
                "template",
                "test_data",
                "testdata",
                "_fixtures",
            }
            or "{{" in part
            for part in path.parts[:-1]
        ):
            warnings.append(f"non_runtime_requirements:{name}")
            continue
        if any(
            word in lowered
            for word in [
                "docs",
                "doc.",
                "lint",
                "benchmark",
                "typing",
                "mypy",
                "pyright",
                "requirements-check",
            ]
        ):
            continue
        for line in requirement_lines(text):
            links = re.fullmatch(r"(.*?)\s*(?:-f|--find-links)(?:\s+|=)(https://\S+)", line)
            if links:
                requirements.append("--find-links=" + links[2])
                line = links[1].strip()
                if not line:
                    continue
            local = re.sub(r"^(?:-e|--editable)\s+", "", line)
            if local.startswith(("./", "../")) or local == "..":
                target = posixpath.normpath(str(path.parent / local))
                if PurePosixPath(target) in scopes:
                    continue
                if target == ".." or target.startswith(("../", "/")):
                    raise ValueError("Local dependency escapes the base snapshot")
                line = "./" + target
            if re.fullmatch(r"(?:-e )?file:\.(?:\[[^]]+\])?", line):
                continue
            if line.startswith(("-r ", "--requirement ", "-c ")):
                continue
            if line in {".", "-e .", "--editable ."} or re.fullmatch(r"(?:-e )?\.\[[^]]+\]", line):
                continue
            if line.startswith("-") and not line.startswith("-e "):
                if line.startswith("--find-links="):
                    requirements.append(line)
                    continue
                warnings.append(f"unsupported_requirement_option:{name}")
                continue
            requirements.append(line)
    requirements = expand_project_extras(requirements, project_extras)
    project_names = {canonicalize_name(name) for name in project_names}
    external_requirements = []
    for value in requirements:
        identity = re.match(
            r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^]]+\])?(?=[<>=!~;\s]|$)", value.strip()
        )
        if identity and canonicalize_name(identity[1]) in project_names:
            continue
        external_requirements.append(value)
    required_tools: set[str] = {
        canonicalize_name(match[1])
        for item in mandatory
        if (match := re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", item.strip()))
    }
    cleaned = sorted(
        {
            result
            for value in external_requirements
            if value.strip() and (result := clean_requirement(value, required_tools=required_tools))
        }
    )
    cleaned = [
        value
        for value in cleaned
        if value.startswith(("git+https://", "https://", "./", "--find-links="))
        or canonicalize_name(Requirement(value).name) not in project_names
    ]
    runtime_requirements = []
    for value in cleaned:
        if value.startswith(("git+https://", "https://", "./", "--find-links=")):
            runtime_requirements.append(value)
            continue
        requirement = Requirement(value)
        if requirement.name.lower() == "python" and not requirement.marker and not requirement.url:
            requires_python.append(str(requirement.specifier))
            warnings.append("python_runtime_from_requirements")
        else:
            runtime_requirements.append(value)
    cleaned = runtime_requirements
    names = {
        Requirement(r).name.lower()
        for r in cleaned
        if not r.startswith(("git+https://", "https://", "./", "--find-links="))
    }
    fallbacks = []
    for name, fallback in {
        "pip": "pip==25.0.1" if Version(python_version) < Version("3.9") else "pip==25.3",
        "setuptools": "setuptools<81",
        "wheel": "wheel",
        "pytest": "pytest>=7,<9",
    }.items():
        if name not in names:
            cleaned.append(fallback)
            fallbacks.append(fallback)
    cleaned.sort()
    changed = {
        path
        for path in candidate.test_paths
        if path.endswith(".py")
        and (
            PurePosixPath(path).name.startswith("test_")
            or PurePosixPath(path).name.endswith("_test.py")
        )
    }
    baseline = changed & existing_tests
    if not baseline:
        nearby = sorted(
            path for path in existing_tests if str(PurePosixPath(path).parent) in test_roots
        )
        baseline = set((nearby or sorted(existing_tests))[:3])
    selected = changed | baseline
    return EnvironmentPlan(
        cleaned,
        sorted(selected) or sorted(test_roots) or ["tests"],
        {name: sha256(text) for name, text in texts.items()},
        sorted(set(warnings)),
        sorted(baseline),
        sorted(str(root) for root in selected_roots),
        sorted(set(requires_python)),
        prod(branches.counts.values()),
        fallbacks,
    )
