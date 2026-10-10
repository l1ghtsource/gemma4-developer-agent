import ast
import configparser
import json
import re
import tarfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from packaging.requirements import InvalidRequirement, Requirement

from gemma4_agent.data_pipeline.models import Candidate, sha256

TEST_GROUPS = {"test", "tests", "testing", "dev", "development"}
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
    "build",
    "wheel",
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

    def key(self) -> str:
        return sha256(json.dumps(self.requirements))


def clean_requirement(value: str) -> str:
    value = value.strip()
    try:
        requirement = Requirement(value)
    except InvalidRequirement as error:
        raise ValueError(f"Unsupported dependency declaration: {value[:120]}") from error
    if requirement.url:
        raise ValueError(f"Dependency URL requires isolated source build: {requirement.name}")
    if requirement.name.lower().replace("_", "-") in SKIP_TOOLS:
        return ""
    return str(requirement)


def requirement_lines(text: str) -> list[str]:
    logical = re.sub(r"\\\s*\n", " ", text)
    result = []
    for line in logical.splitlines():
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"\s+--hash(?:=|\s+)sha256:[0-9a-fA-F]{64}(?=\s|$)", "", line)
        result.append(line.strip())
    return result


def setup_requirements(text: str) -> list[str]:
    tree = ast.parse(text)
    values: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
    result = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        if name != "setup":
            continue
        for keyword in node.keywords:
            if keyword.arg not in {
                "install_requires",
                "setup_requires",
                "tests_require",
                "extras_require",
            }:
                continue
            try:
                value = (
                    values.get(keyword.value.id)
                    if isinstance(keyword.value, ast.Name)
                    else ast.literal_eval(keyword.value)
                )
            except (ValueError, TypeError):
                continue
            if isinstance(value, dict):
                value = [
                    item for group, items in value.items() if group in TEST_GROUPS for item in items
                ]
            if isinstance(value, (list, tuple)):
                result.extend(item for item in value if isinstance(item, str))
    return result


def poetry_requirement(name: str, declaration: str | dict[str, object]) -> str:
    if name.lower() == "python":
        return ""
    if not isinstance(declaration, (str, dict)):
        raise ValueError("Conditional Poetry dependency needs an explicit environment profile")
    value = declaration if isinstance(declaration, str) else declaration.get("version", "*")
    if not isinstance(value, str):
        raise ValueError("Unsupported Poetry version declaration")
    if isinstance(declaration, dict) and any(k in declaration for k in {"git", "path", "url"}):
        raise ValueError("Poetry source dependency requires an isolated source build")
    if value == "*":
        return name
    if value.startswith(("^", "~")):
        parts = [int(part) for part in value[1:].split(".")]
        lower = value[1:]
        if value[0] == "^":
            index = next((i for i, part in enumerate(parts) if part), len(parts) - 1)
        else:
            index = max(0, len(parts) - 2)
        upper = parts[: index + 1]
        upper[index] += 1
        return f"{name}>={lower},<{'.'.join(str(p) for p in upper)}"
    return name + ("==" if value[0].isdigit() else "") + value


def infer_environment(snapshot: Path, candidate: Candidate) -> EnvironmentPlan:
    texts: dict[str, str] = {}
    existing_tests: set[str] = set()
    test_roots = set()
    for path in candidate.test_paths:
        parts = PurePosixPath(path).parts
        if not path.endswith(".py"):
            continue
        root = next(
            (i for i, part in enumerate(parts) if part in {"tests", "test", "testing"}), None
        )
        test_roots.add(str(PurePosixPath(path).parent) if root is not None else path)
    with tarfile.open(snapshot) as archive:
        for member in archive:
            path = PurePosixPath(member.name.removeprefix("./"))
            if (
                not member.isfile()
                or path.is_absolute()
                or ".." in path.parts
                or member.size > 1024 * 1024
            ):
                continue
            name = path.as_posix()
            if ".git" in path.parts:
                continue
            if path.suffix == ".py" and (
                path.name.startswith("test_") or path.name.endswith("_test.py")
            ):
                existing_tests.add(name)
            if len(path.parts) <= 3 and (
                path.name in {"pyproject.toml", "setup.cfg", "setup.py", "pytest.ini", "tox.ini"}
                or (path.suffix in {".txt", ".in"} and "requirements" in name.lower())
            ):
                source = archive.extractfile(member)
                if source:
                    texts[name] = source.read().decode("utf-8", errors="replace")
    requirements = ["pip==25.3", "setuptools==80.9.0", "pytest==8.4.2"]
    warnings = []
    if "pyproject.toml" in texts:
        metadata = tomllib.loads(texts["pyproject.toml"])
        requirements.extend(metadata.get("build-system", {}).get("requires", []))
        if metadata.get("build-system", {}).get("build-backend") == "hatchling.build":
            requirements.append("editables==0.5")
        project = metadata.get("project", {})
        requirements.extend(project.get("dependencies", []))
        for group, items in project.get("optional-dependencies", {}).items():
            if group.lower() in TEST_GROUPS:
                requirements.extend(items)
        for group, items in metadata.get("dependency-groups", {}).items():
            if group.lower() in TEST_GROUPS:
                requirements.extend(item for item in items if isinstance(item, str))
        poetry = metadata.get("tool", {}).get("poetry", {})
        if poetry:
            requirements.extend(
                poetry_requirement(name, value)
                for name, value in poetry.get("dependencies", {}).items()
            )
            requirements.extend(
                poetry_requirement(name, value)
                for name, value in poetry.get("dev-dependencies", {}).items()
            )
            for name, group in poetry.get("group", {}).items():
                if name in TEST_GROUPS:
                    requirements.extend(
                        poetry_requirement(dep, value)
                        for dep, value in group.get("dependencies", {}).items()
                    )
    if "setup.py" in texts:
        requirements.extend(setup_requirements(texts["setup.py"]))
    if "setup.cfg" in texts:
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read_string(texts["setup.cfg"])
        requirements.extend(cfg.get("options", "install_requires", fallback="").splitlines())
        requirements.extend(cfg.get("options", "setup_requires", fallback="").splitlines())
        if cfg.has_section("options.extras_require"):
            for group, value in cfg.items("options.extras_require"):
                if group.lower() in TEST_GROUPS:
                    requirements.extend(value.splitlines())
    for name, text in texts.items():
        path = PurePosixPath(name)
        if re.match(r"py3\d+(?:[-_.]|$)", path.stem):
            matching = sorted(
                key
                for key in texts
                if PurePosixPath(key).parent == path.parent
                and re.match(r"py312(?:[-_.]|$)", PurePosixPath(key).stem)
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
        if any(word in lowered for word in ["docs", "doc.", "lint", "benchmark", "typing"]):
            continue
        for line in requirement_lines(text):
            if line.startswith(("-r ", "--requirement ", "-c ")):
                continue
            if line.startswith("-"):
                warnings.append(f"unsupported_requirement_option:{name}")
                continue
            requirements.append(line)
    cleaned = sorted(
        {result for value in requirements if value.strip() and (result := clean_requirement(value))}
    )
    cleaned = [
        r for r in cleaned if Requirement(r).name.lower() not in {"pip", "setuptools", "pytest"}
    ]
    cleaned.extend(["pip==25.3", "setuptools==80.9.0", "pytest==8.4.2"])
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
    )
