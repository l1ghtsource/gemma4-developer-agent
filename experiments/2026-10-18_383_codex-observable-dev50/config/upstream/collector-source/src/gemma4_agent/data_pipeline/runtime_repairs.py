import json
import re
import tarfile
from pathlib import Path, PurePosixPath

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from gemma4_agent.data_pipeline.models import Candidate, write_json

SYSTEM_LIBRARIES = {
    "libGL.so": "libgl1",
    "libEGL.so": "libegl1",
    "libGLESv2.so": "libgles2",
    "GL ES 2.0 library not found": "libgles2",
    "libgomp.so": "libgomp1",
    "libsndfile.so": "libsndfile1",
}


def local_module_paths(root: Path, candidate: Candidate, text: str) -> list[str]:
    modules = set(
        re.findall(r"(?:ModuleNotFoundError|ImportError): No module named ['\"]([\w.]+)", text)
    )
    snapshot = root / "candidates" / candidate.task_id / "snapshot.tgz"
    if not modules or not snapshot.exists():
        return []
    parents: dict[str, set[str]] = {module: set() for module in modules}
    with tarfile.open(snapshot) as archive:
        for member in archive:
            path = PurePosixPath(member.name.removeprefix("./"))
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                continue
            if any(
                part in {"tests", "test", "fixtures", ".git", "examples"} for part in path.parts
            ):
                continue
            for module in modules:
                package = PurePosixPath(*module.split("."))
                suffixes = [str(package / "__init__.py"), str(package) + ".py"]
                for suffix in suffixes:
                    name = str(path)
                    if name == suffix or name.endswith("/" + suffix):
                        prefix = name.removesuffix(suffix).rstrip("/")
                        if any(
                            PurePosixPath(changed).is_relative_to(path.parent)
                            for changed in candidate.production_paths
                        ):
                            parents[module].add("/workspace" + ("/" + prefix if prefix else ""))
    return sorted({next(iter(paths)) for paths in parents.values() if len(paths) == 1})


def declared_django_settings(root: Path, candidate: Candidate) -> list[str]:
    snapshot = root / "candidates" / candidate.task_id / "snapshot.tgz"
    if not snapshot.exists():
        return []
    plan = root / "environment-plan.json"
    install_paths = (
        json.loads(plan.read_text()).get("install_paths", ["."]) if plan.exists() else ["."]
    )
    config_roots = {PurePosixPath(path) for path in install_paths}
    declarations: set[str] = set()
    modules: set[str] = set()
    with tarfile.open(snapshot) as archive:
        for member in archive:
            path = PurePosixPath(member.name.removeprefix("./"))
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                continue
            if path.suffix == ".py":
                modules.add(str(path.with_suffix("")))
            if path.parent not in config_roots or path.name not in {
                "tox.ini",
                "pytest.ini",
                "setup.cfg",
                "pyproject.toml",
            }:
                continue
            source = archive.extractfile(member) if member.size <= 1024 * 1024 else None
            if source is not None:
                declarations.update(
                    re.findall(
                        r"(?:\bDJANGO_SETTINGS_MODULE\s*[:=]\s*['\"]?|--settings(?:=|\s+))"
                        r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)",
                        source.read().decode(errors="replace"),
                    )
                )
    if len(declarations) != 1:
        return []
    name = next(iter(declarations))
    module = name.replace(".", "/")
    return [name] if module in modules or module + "/__init__" in modules else []


def observed_runtime_repairs(
    root: Path, candidate: Candidate, missing_requirements: list[str]
) -> dict[str, list[str]]:
    paths = sorted((root / "candidates").glob("*/verification/base-*/run.log"))
    paths += sorted((root / "candidates").glob("*/build/build.log"))
    text = "\n".join(path.read_text(errors="replace") for path in paths)
    own_name = canonicalize_name(candidate.repo.rsplit("/", 1)[-1])
    requirements = {
        value
        for value in missing_requirements
        if canonicalize_name(Requirement(value).name) != own_name
    }
    if "mcp.server.fastmcp" in text and "FastMCP was renamed" in text:
        requirements.add("mcp<2")
    if "ModuleNotFoundError: No module named 'imp'" in text:
        requirements.add("python<3.12")
    if "ForwardRef._evaluate() missing 1 required keyword-only argument: 'recursive_guard'" in text:
        requirements.add("python<3.11")
    django_settings = (
        declared_django_settings(root, candidate) if "settings are not configured" in text else []
    )
    if django_settings:
        requirements.add("pytest-django")
    packages = {package for marker, package in SYSTEM_LIBRARIES.items() if marker in text}
    for executable, package in {"rsync": "rsync", "ffmpeg": "ffmpeg", "dot": "graphviz"}.items():
        if re.search(r"No such file or directory: ['\"]" + executable + r"['\"]", text):
            packages.add(package)
    services = set()
    if "redis.exceptions.ConnectionError" in text and any(
        port in text for port in ["6379", "localhost"]
    ):
        services.add("redis")
        packages.add("redis-server")
    if any(
        marker in text
        for marker in [
            "psycopg2.OperationalError",
            "psycopg.OperationalError",
            "django.db.utils.OperationalError",
        ]
    ) and any(marker in text for marker in ["5432", ".s.PGSQL"]):
        services.add("postgresql")
        packages.add("postgresql")
    database_url = []
    plan = root / "environment-plan.json"
    if "No DATABASE_URL environment variable set" in text and plan.exists():
        dependencies = json.loads(plan.read_text()).get("requirements", [])
        if any(
            Requirement(value).name.lower().startswith("psycopg")
            for value in dependencies
            if not value.startswith(("./", "--", "https:", "git+"))
        ):
            services.add("postgresql")
            packages.add("postgresql")
            database_url = ["postgresql://postgres@127.0.0.1:5432/postgres"]
    return {
        "requirements": sorted(requirements),
        "system_packages": sorted(packages),
        "services": sorted(services),
        "python_paths": local_module_paths(root, candidate, text),
        "database_url": database_url,
        "django_settings": django_settings,
    }


def apply_runtime_repairs(
    output: Path, candidate: Candidate, root: Path, missing_requirements: list[str]
) -> bool:
    repairs = observed_runtime_repairs(root, candidate, missing_requirements)
    changed = False
    extras_path = output / "extra-dependencies" / (candidate.task_id + ".json")
    extras = json.loads(extras_path.read_text()) if extras_path.exists() else []
    additions = sorted(set(extras) | set(repairs["requirements"]))
    if additions != sorted(extras):
        write_json(extras_path, additions)
        changed = True
    if any(
        repairs[key]
        for key in [
            "system_packages",
            "services",
            "python_paths",
            "database_url",
            "django_settings",
        ]
    ):
        runtime_path = output / "runtime-profiles" / (candidate.task_id + ".json")
        runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
        repository = runtime.setdefault("repository", {})
        original = repository.get("system_packages", [])
        packages = sorted(set(original) | set(repairs["system_packages"]))
        services = sorted(set(repository.get("services", [])) | set(repairs["services"]))
        previous = json.dumps(runtime, sort_keys=True)
        repository["system_packages"] = packages
        if services:
            repository["services"] = services
        if "postgresql" in services:
            runtime["runtime_user"] = "postgres"
            environment = repository.setdefault("environment", {})
            environment.setdefault("PGHOST", "127.0.0.1")
            environment.setdefault("PGUSER", "postgres")
        if repairs["database_url"]:
            repository.setdefault("environment", {}).setdefault(
                "DATABASE_URL", repairs["database_url"][0]
            )
        if repairs["django_settings"]:
            repository.setdefault("environment", {}).setdefault(
                "DJANGO_SETTINGS_MODULE", repairs["django_settings"][0]
            )
        if repairs["python_paths"]:
            environment = repository.setdefault("environment", {})
            paths = [
                *environment.get("PYTHONPATH", "/workspace:/workspace/src").split(":"),
                *repairs["python_paths"],
            ]
            environment["PYTHONPATH"] = ":".join(dict.fromkeys(paths))
        if json.dumps(runtime, sort_keys=True) != previous:
            write_json(runtime_path, runtime)
            changed = True
    return changed
