import hashlib
import json
import shlex
from pathlib import Path
from typing import Any

SWE_ENVIRONMENT_POLICY: dict[str, Any] = {
    "name": "swe-environment-v1",
    "source_commit": "3ea751c087f32b16e039a2233dd6eefecef325d5",
    "wrapper_directory": "/opt/native-swe-python",
    "commands": ["python", "python3"],
    "import_policy": "Native tool libraries, current PYTHONPATH, then the initial prepared task PYTHONPATH",
    "scope": "Private persistent-shell PATH wrappers; task packages, tool source, ReX server and evaluator environment remain unchanged",
}


def python_wrapper(executable: str, prepared_path: str, tool_paths: list[str]) -> str:
    """Preserve task imports in child Python processes without changing shell state."""
    if not Path(executable).is_absolute():
        raise ValueError("Prepared task Python must have an absolute executable path")
    prefix = ":".join(tool_paths)
    return (
        "#!/bin/sh\n"
        + "PYTHONPATH="
        + shlex.quote(prefix + ":")
        + '"${PYTHONPATH:+$PYTHONPATH:}"'
        + shlex.quote(prepared_path)
        + "\nexport PYTHONPATH\nexec "
        + shlex.quote(executable)
        + ' "$@"\n'
    )


def install_swe_environment(
    env: Any, request: dict[str, Any], output: Path, bundles: list[Path]
) -> dict[str, Any]:
    """Install a declared private adapter before the original native tools are loaded."""
    if request.get("swe_environment_policy") != SWE_ENVIRONMENT_POLICY:
        raise ValueError("Unknown frozen SWE-agent environment policy")
    capture = (
        "import os,shutil,json; print(json.dumps({"
        "'pythonpath':os.getenv('PYTHONPATH',''),"
        "'executables':{n:shutil.which(n) for n in ['python','python3']}}))"
    )
    initial = json.loads(env.communicate("python -c " + shlex.quote(capture), check="raise"))
    directory = SWE_ENVIRONMENT_POLICY["wrapper_directory"]
    libraries = [
        "/root/tools/" + bundle.name + "/lib" for bundle in bundles if (bundle / "lib").is_dir()
    ]
    manifest: dict[str, Any] = {
        "policy": SWE_ENVIRONMENT_POLICY,
        "initial": initial,
        "tool_libraries": libraries,
        "wrappers": {},
    }
    env.communicate("mkdir -p " + shlex.quote(directory), check="raise")
    for name in SWE_ENVIRONMENT_POLICY["commands"]:
        executable = initial["executables"][name]
        if not isinstance(executable, str) or Path(executable).is_relative_to(directory):
            raise ValueError("Missing original task Python or recursive native wrapper")
        script = python_wrapper(executable, initial["pythonpath"], libraries)
        path = directory + "/" + name
        env.write_file(path, script)
        env.communicate("chmod 755 " + shlex.quote(path), check="raise")
        manifest["wrappers"][name] = {
            "path": path,
            "original_executable": executable,
            "sha256": hashlib.sha256(script.encode()).hexdigest(),
        }
    env.communicate("export PATH=" + shlex.quote(directory + ":") + '"$PATH"', check="raise")
    (output / "environment_adapter.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def audit_swe_environment(env: Any, output: Path) -> dict[str, Any]:
    """Observe prepared interpreter and native registry after original tool installation."""
    capture = (
        "import os,sys,json,registry; print(json.dumps({"
        "'executable':sys.executable,'pythonpath':os.getenv('PYTHONPATH'),"
        "'registry_path':registry.__file__,'workspace':os.getcwd()}))"
    )
    measured = json.loads(env.communicate("python3 -c " + shlex.quote(capture), check="raise"))
    manifest = json.loads((output / "environment_adapter.json").read_text())
    measured["wrapper_hashes"] = {
        name: hashlib.sha256(env.read_file(record["path"]).encode()).hexdigest()
        for name, record in manifest["wrappers"].items()
    }
    (output / "environment_audit.json").write_text(json.dumps(measured, indent=2) + "\n")
    return measured


def verify_swe_environment(output: Path) -> dict[str, Any]:
    """Require the exact registered wrapper bytes and an observed original registry."""
    manifest = json.loads((output / "environment_adapter.json").read_text())
    if manifest.get("policy") != SWE_ENVIRONMENT_POLICY:
        raise ValueError("SWE-agent environment evidence has a different policy")
    wrappers = manifest["wrappers"]
    if set(wrappers) != set(SWE_ENVIRONMENT_POLICY["commands"]):
        raise ValueError("SWE-agent environment evidence is missing a Python wrapper")
    for name, record in wrappers.items():
        script = python_wrapper(
            manifest["initial"]["executables"][name],
            manifest["initial"]["pythonpath"],
            manifest["tool_libraries"],
        )
        if record != {
            "path": SWE_ENVIRONMENT_POLICY["wrapper_directory"] + "/" + name,
            "original_executable": manifest["initial"]["executables"][name],
            "sha256": hashlib.sha256(script.encode()).hexdigest(),
        }:
            raise ValueError("SWE-agent environment wrapper differs from its declared adapter")
    observed = json.loads((output / "environment_audit.json").read_text())
    if observed.get("registry_path") != "/root/tools/registry/lib/registry.py":
        raise ValueError("SWE-agent environment did not load the original registry")
    if observed.get("wrapper_hashes") != {
        name: record["sha256"] for name, record in wrappers.items()
    }:
        raise ValueError("Installed SWE-agent Python wrappers differ from recorded bytes")
    return manifest
