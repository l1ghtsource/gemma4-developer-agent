import json
import re
import shlex
import tomllib
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

NativePreparationProfile = Literal["legacy", "bounded_native_v1", "bounded_native_v2"]

SOURCE_WHEEL_COMMAND = (
    "python -m pip --disable-pip-version-check wheel --no-cache-dir --no-deps "
    "--no-build-isolation --no-index --wheel-dir /tmp/native-bootstrap-wheels ."
)

_PYPROJECT_QUERY = """import base64,json,pathlib,stat
p=pathlib.Path('pyproject.toml')
try:
    if not stat.S_ISREG(p.lstat().st_mode):
        raise ValueError('pyproject.toml is not a regular file')
    with p.open('rb') as stream:
        data=stream.read(131073)
    if len(data)>131072:
        raise ValueError('pyproject.toml exceeds the preparation profile')
    result={'present':True,'bytes_b64':base64.b64encode(data).decode()}
except FileNotFoundError:
    result={'present':False}
print(json.dumps(result))
"""

_VERSION_QUERY = """import hashlib,json,pathlib,stat,sys
p=pathlib.Path(json.loads(sys.argv[1]))
try:
    if not stat.S_ISREG(p.lstat().st_mode):
        raise ValueError('Declared version file is not a regular file')
    with p.open('rb') as stream:
        data=stream.read(65537)
    if len(data)>65536:
        raise ValueError('Declared version file exceeds the preparation profile')
    result={'present':True,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
except FileNotFoundError:
    result={'present':False}
print(json.dumps(result))
"""


@dataclass(frozen=True)
class SourceBuildPlan:
    version_file: str
    backend: Literal["setuptools.build_meta", "hatchling.build"] = "setuptools.build_meta"


def preparation_profile(value: object) -> NativePreparationProfile:
    if type(value) is not str or value not in {
        "legacy",
        "bounded_native_v1",
        "bounded_native_v2",
    }:
        raise ValueError("Unsupported native preparation profile")
    return value


def _version_file_path(path: object) -> str:
    if (
        not isinstance(path, str)
        or not re.fullmatch(r"[A-Za-z0-9_./-]{1,240}", path)
        or PurePosixPath(path).is_absolute()
        or PurePosixPath(path).as_posix() != path
        or any(part in {".", "..", ".git", "test", "tests", "testing"} for part in path.split("/"))
        or PurePosixPath(path).name.startswith("test_")
        or PurePosixPath(path).name in {"conftest.py", "setup.py"}
        or not path.endswith(".py")
    ):
        raise ValueError("Unsupported SCM version-file path")
    return path


def _hatch_build_plan(tool: dict[str, object], build: object) -> SourceBuildPlan | None:
    hatch = tool.get("hatch", {})
    if not isinstance(hatch, dict):
        raise ValueError("Unsupported Hatch table")
    version = hatch.get("version", {})
    if not isinstance(version, dict):
        raise ValueError("Unsupported Hatch version table")
    if version.get("source") != "vcs":
        return None
    configured_build = hatch.get("build", {})
    if not isinstance(configured_build, dict):
        raise ValueError("Unsupported Hatch build table")
    hooks = configured_build.get("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError("Unsupported Hatch hooks table")
    vcs = hooks.get("vcs", {})
    if not isinstance(vcs, dict):
        raise ValueError("Unsupported Hatch VCS hook")
    if "version-file" not in vcs:
        return None
    path = _version_file_path(vcs["version-file"])
    if (
        not isinstance(build, dict)
        or build.get("build-backend") != "hatchling.build"
        or "backend-path" in build
    ):
        raise ValueError("Unsupported Hatch VCS build backend")
    return SourceBuildPlan(version_file=path, backend="hatchling.build")


def source_build_plan(
    original: bytes, *, profile: NativePreparationProfile = "bounded_native_v1"
) -> SourceBuildPlan | None:
    """Select an explicit missing SCM version-file bootstrap without rewriting project data."""
    if preparation_profile(profile) == "legacy":
        raise ValueError("Source build requires a bounded native preparation profile")
    if len(original) > 131072:
        raise ValueError("pyproject.toml exceeds the preparation profile")
    data = tomllib.loads(original.decode("utf-8"))
    tool = data.get("tool", {})
    if not isinstance(tool, dict):
        raise ValueError("Unsupported project tool table")
    scm = tool.get("setuptools_scm")
    if scm is None:
        return (
            _hatch_build_plan(tool, data.get("build-system"))
            if profile == "bounded_native_v2"
            else None
        )
    if not isinstance(scm, dict):
        raise ValueError("Unsupported setuptools_scm table")
    selected = [name for name in ("version_file", "write_to") if name in scm]
    if not selected:
        return None
    if len(selected) != 1:
        raise ValueError("Ambiguous SCM version-file declarations")
    path = _version_file_path(scm[selected[0]])
    build = data.get("build-system", {})
    if (
        not isinstance(build, dict)
        or build.get("build-backend") != "setuptools.build_meta"
        or "backend-path" in build
    ):
        raise ValueError("Unsupported SCM build backend")
    return SourceBuildPlan(version_file=path)


def pyproject_query_command() -> str:
    return shlex.join(["python", "-B", "-c", _PYPROJECT_QUERY])


def version_file_query_command(plan: SourceBuildPlan) -> str:
    return shlex.join(["python", "-B", "-c", _VERSION_QUERY, json.dumps(plan.version_file)])
